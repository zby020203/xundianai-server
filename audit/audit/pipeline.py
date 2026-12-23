"""端到端流水线（单图）。

    image
      -> 质量 / 拼接 / 摩尔纹（规则，永远可用）
      -> YOLO 检测瓶体（可选，缺权重则降级）
      -> 1:N 检索（可选，无索引则跳过）
      -> VLM 语义判定（可选，OpenAI 兼容服务不通则降级）
      -> 证据融合 -> 结论 + 是否转人工
"""
from __future__ import annotations

import os
import time
from typing import Dict, Optional

import numpy as np

from . import business_rules, fusion, imageops, rules
from .beverage_check import BeverageClient, UnifiedVLMClient
from .config import Config
from .detect import Detector
from .embed import Embedder
from .logutil import get_logger
from .prescreen import Prescreen
from .retrieve import Index
from .vlm import VLMClient
from .round7 import Round7Client

log = get_logger(__name__)

# 预筛头类别名（heads.npz 键 / train_prescreen_head 的 --category）→ 规则名。
# 两套命名只在纵深一类不同（depth_insufficient vs depth），覆盖守卫必须先归一再比对，
# 否则启用纵深类时永远判“覆盖不足”而强制直通，预筛形同虚设（round5 四类评测实测 274/274 直通）。
PSEUDO_TO_RULE = {"scene_error": "scene_error", "depth_insufficient": "depth",
                 "empty_bottle": "empty_bottle", "screen": "screen"}


class Pipeline:
    def __init__(self, cfg: Optional[Config] = None, use_vlm: bool = True, use_detector: bool = True):
        self.cfg = cfg or Config.load()
        self.use_vlm = use_vlm
        self.use_detector = use_detector
        self.detector_enabled = use_detector and bool(self.cfg.get("detector.enabled", True))
        self.detector = Detector(self.cfg.get("detector", {}), self.cfg.abspath("paths.model_root"))
        self.prescreen = Prescreen(self.cfg.get("prescreen", {}))
        self.business_enabled = self.cfg.get("business.enabled", False)
        mode = self.cfg.get("business.mode", "dual")  # 旧配置保持原流程
        if self.business_enabled and mode not in ("unified", "dual", "round7"):
            raise ValueError("business.mode 仅支持 unified、dual 或 round7")
        self.round7 = self.business_enabled and mode == "round7"
        self.unified = self.business_enabled and mode in ("unified", "round7")
        vlm_cfg = self.cfg.get("vlm", {})
        client = Round7Client if self.round7 else UnifiedVLMClient if self.unified else VLMClient
        self.vlm = client(vlm_cfg)
        if self.business_enabled and use_vlm and not self.unified:
            self.beverage = BeverageClient(vlm_cfg, self.cfg.get("business.beverage_vlm", {}))
        self.embedder = Embedder(self.cfg.get("embedder", {}))
        self.index = Index.load(self.cfg.abspath("paths.index_path"))
        log.info("初始化：预筛=%s | VLM=%s%s | 检测=%s | 索引=%d 条%s",
                 self.prescreen.status,
                 "开" if use_vlm else "关",
                 f"({self.cfg.get('vlm.model', '?')} via {self.vlm.api})" if use_vlm else "",
                 "开" if self.detector_enabled else "关（架构移除，配置关闭）",
                 self.index.size,
                 "" if self.index.size else "（未建，跨图规则不可用）")
        # 换模型时最容易忘改的两个开关，开局就亮出来，不用等到看结果才发现口径不对。
        log.info("模型语义开关：detector.target=%s | VLM 缺陷补偿=%s",
                 self.detector.target,
                 ", ".join(self.vlm.compensations) if self.vlm.compensations else "关（微调模型模式）")

    # ------------------------------------------------------------ 路径

    def resolve(self, image: str) -> str:
        if os.path.isabs(image) and os.path.exists(image):
            return image
        root = self.cfg.abspath("paths.dataset_root")
        cand = os.path.join(root, image)
        return cand if os.path.exists(cand) else image

    # ------------------------------------------------------------ 主流程

    def run(self, image: str, store_id: Optional[str] = None, visit_id: Optional[str] = None) -> Dict[str, object]:
        t0 = time.time()
        log.info("开始处理：%s", image)
        path = self.resolve(image)
        timings: Dict[str, float] = {}
        stages: Dict[str, object] = {}

        if not os.path.exists(path):
            log.error("图片不存在，直接返回错误：%s", path)
            return {"status": "error", "error": f"图片不存在: {path}", "image": image}
        if path != os.path.abspath(image):
            log.debug("路径解析为：%s", path)

        im = imageops.load_image(path)
        stages["quality"] = imageops.summarize(im, self.cfg.get("quality", {}))
        timings["quality"] = round(time.time() - t0, 3)
        q = stages["quality"]
        log.info("[quality] %.2fs -> %sx%s blur=%s%s composite=%s(corr=%s) moire=%s%s",
                 timings["quality"], q["width"], q["height"], q["blur"],
                 " 模糊!" if q["blurry"] else "", q["composite"], q["composite_corr"], q["moire"],
                 " 尺寸偏小!" if q["too_small"] else "")

        # ---- 模型 B 预筛（质量之后、检索之前）----
        rgb = np.asarray(im)
        t = time.time()
        prescreen_out = self.prescreen.predict(rgb)
        timings["prescreen"] = round(time.time() - t, 3)
        stages["prescreen"] = prescreen_out
        raw_filtered = prescreen_out.get("status") == "ok" and not prescreen_out.get("pass_through", True)
        # 覆盖守卫：B 只会筛它学过的类别。若本期启用的 VLM 依赖类里有 B 不会的，
        # 强制直通——宁可多跑 VLM，绝不把“没查”洗成“没问题”（逐类交付 rollout 期的安全保险）。
        enabled = ["场景错误"] if self.round7 else self.cfg.get("enabled_categories", None)
        if enabled is None:
            required = set(fusion.VLM_DEPENDENT_RULES)
        else:
            required = {r for r in fusion.VLM_DEPENDENT_RULES
                        if fusion.RULE_TO_LABEL.get(r) in set(enabled)}
        if self.business_enabled:
            required.add("scene_error")  # 所有稽查候选都必须先满足场景异常
        covered = {PSEUDO_TO_RULE.get(c, c) for c in self.prescreen.categories}
        coverage_ok = required <= covered
        filtered = raw_filtered and coverage_ok
        if raw_filtered and not coverage_ok:
            prescreen_out["coverage_gap"] = True
            log.warning("[prescreen] 覆盖不足：启用VLM类%s 超出 B 覆盖%s，强制直通保正确性",
                        sorted(required), sorted(covered))
        log.info("[prescreen] %.2fs -> status=%s pass_through=%s scores=%s%s",
                 timings["prescreen"], prescreen_out.get("status"),
                 prescreen_out.get("pass_through"), prescreen_out.get("scores"),
                 "（预筛排除，跳过 VLM）" if filtered else "")

        det = {"status": "skipped", "target": self.detector.target,
               "bottles": [], "n_bottles": 0, "rows": 0}
        if self.detector_enabled:
            log.info("[detect] YOLO 推理中（imgsz=%s device=%s，CPU 上约 20~60s）...",
                     self.cfg.get("detector.imgsz", 1280), self.cfg.get("detector.device", "cpu"))
            t = time.time()
            det = self.detector.predict(path)
            timings["detect"] = round(time.time() - t, 3)
            log.info("[detect] %.2fs -> status=%s target=%s 瓶=%s 行=%s%s",
                     timings["detect"], det.get("status"), det.get("target"),
                     det.get("n_bottles"), det.get("rows"),
                     "" if det.get("status") == "ok" else f"（{det.get('error', '')}）")
        else:
            log.info("[detect] 跳过（架构移除/配置关闭或 --no-detect），无 CV 佐证（target=%s 语义仍参与安全阀）",
                     self.detector.target)
        stages["detect"] = det

        t = time.time()
        matches, emb_status = [], "skipped"
        if self.index.size > 0:
            try:
                v = self.embedder.encode(im)
                matches = self.index.search(v, int(self.cfg.get("retrieval.top_k", 5)))
                # 排除自匹配：索引含查询图自身时 sim=1.0 会让跨图骨架规则恒命中自己。
                rel = os.path.relpath(path, self.cfg.abspath("paths.dataset_root")).replace(os.sep, "/")
                n0 = len(matches)
                matches = [m for m in matches
                           if str(m.get("image_path", "")).replace("\\", "/") != rel]
                emb_status = f"ok({self.embedder.backend})"
                log.info("[retrieval] %.2fs -> 后端=%s 索引=%d 命中=%d（剔除自匹配 %d）top1=%s %s",
                         time.time() - t, self.embedder.backend, self.index.size, len(matches),
                         n0 - len(matches),
                         round(float(matches[0]["similarity"]), 4) if matches else "-",
                         matches[0].get("store_id", "") if matches else "")
            except Exception as e:
                emb_status = f"error:{e}"
                log.warning("[retrieval] 失败：%s", e)
        else:
            log.info("[retrieval] 无索引，跳过（跨图类问题不可判）")
        timings["retrieval"] = round(time.time() - t, 3)
        stages["retrieval"] = {"status": emb_status, "index_size": self.index.size, "matches": matches[:3]}

        vlm_out: Dict[str, object] = {"status": "skipped"}
        if filtered:
            vlm_out = {"status": "prescreen_filtered"}
            log.info("[vlm] 预筛排除，跳过 VLM（各类可疑概率低于阈值）")
        elif self.use_vlm:
            t = time.time()
            if self.vlm.available():
                vlm_out = self.vlm.judge(im)
            else:
                vlm_out = {"status": "unavailable", "error": "VLM 服务未响应"}
                log.error("[vlm] 服务无响应（%s api=%s），本图转人工",
                          self.vlm.root, self.vlm.api)
            timings["vlm"] = round(time.time() - t, 3)
            if vlm_out.get("status") == "ok":
                log.info("[vlm] %.2fs -> scene=%s depth=%s 空瓶=%s is_screen=%s conf=%s",
                         timings["vlm"], vlm_out.get("scene"), vlm_out.get("depth"),
                         vlm_out.get("empty_bottle_count"), vlm_out.get("is_screen"),
                         vlm_out.get("confidence"))
            else:
                log.warning("[vlm] %.2fs -> status=%s %s",
                            timings["vlm"], vlm_out.get("status"), vlm_out.get("error", ""))
        else:
            log.info("[vlm] 跳过（--no-vlm），场景/纵深/空瓶/拍屏均不可判")
        stages["vlm"] = vlm_out

        # ---- 规则 ----
        if matches and not store_id:
            log.warning("[retrieval] 有命中但未提供 store_id，无法区分同店/异店，"
                        "判重只能低置信转人工（用 --store-id 传入）")
        hits = {
            "composite": rules.rule_composite(stages["quality"],
                                              float(self.cfg.get("quality.composite_corr_threshold",
                                                                 rules.COMPOSITE_CORR_THRESHOLD))),
            **({} if self.round7 else {
                "single_row": rules.rule_single_row(det),
                "empty_bottle": rules.rule_empty_bottle(vlm_out, det),
            }),
            "screen": rules.rule_screen(vlm_out),
            "scene_error": rules.rule_scene_error(vlm_out),
            "depth": rules.rule_depth(vlm_out, det),
            "reuse_other_store": rules.rule_reuse(
                matches,
                float(self.cfg.get("retrieval.reuse_similarity", 0.92)),
                store_id,
            ),
        }
        for name, (ok, conf, ev) in hits.items():
            if ok:
                log.info("[rule:%s] 命中 conf=%.2f | %s", name, conf, ev)
            else:
                log.debug("[rule:%s] 未命中 | %s", name, ev)
        vlm_ok = str(vlm_out.get("status")) == "ok" or filtered
        verdict = fusion.fuse(hits, vlm_ok, self.cfg.get("fusion", {}),
                              enabled)
        business = {"decision": "disabled", "suspected": False}
        beverage = {"status": "skipped"}
        if self.business_enabled:
            # 使用未按展示类别裁剪的规则证据，不能用主标签代替场景和纵深。
            if self.unified and vlm_out.get("status") == "ok":
                # 首轮已包含所有观察，耗时全部计入 vlm；独立复核没有新增推理开销。
                timings["beverage"] = 0.0
                beverage = self.vlm.beverage_result(vlm_out)
                beverage["prompt_version"] = self.vlm.prompt_version
            business = business_rules.decide(vlm_out, hits, beverage if self.unified else None,
                                             unified=self.unified)
            if self.unified and not business["candidate"]:
                # 与 V1 一致，名单候选以外的图片不计入他牌复核统计。
                beverage = {"status": "skipped", "prompt_version": beverage.get("prompt_version", "")}
            if not self.unified and business["candidate"]:
                t = time.time()
                try:
                    beverage = self.beverage.judge(im)
                except Exception as exc:
                    log.exception("[beverage] 专项复核异常")
                    beverage = {"status": "error", "error": str(exc)}
                timings["beverage"] = round(time.time() - t, 3)
                beverage["prompt_version"] = self.beverage.prompt_version
                business = business_rules.decide(vlm_out, hits, beverage)
            if self.round7:
                business["version"] = "scene_audit_round7"
            log.info("[business] %s | %s", business["decision"], business["reason"])
        stages["beverage"] = beverage
        timings["total"] = round(time.time() - t0, 3)
        log.info("[fusion] %s | 多标签=%s | conf=%s | route=%s | total=%.1fs",
                 verdict["label_main"], ",".join(verdict["label_all"]) or "-",
                 verdict["confidence"], verdict["route"], timings["total"])

        # ---- 降级声明：任何没真正跑的环节都必须写在这里 ----
        degraded = []
        if business.get("candidate") and beverage.get("status") != "ok":
            degraded.append(f"beverage:{beverage.get('status')}")
        ps_status = prescreen_out.get("status")
        if ps_status != "ok":
            degraded.append(prescreen_out.get("degraded") or f"prescreen:{ps_status}")
        if prescreen_out.get("coverage_gap"):
            degraded.append("prescreen:coverage_gap_forced_passthrough")
        if not self.detector_enabled:
            degraded.append("detect:disabled")
        elif det.get("status") != "ok":
            degraded.append(f"detect:{det.get('status')}")
        if not self.use_vlm:
            degraded.append("vlm:disabled_by_flag")
        elif vlm_out.get("status") != "ok":
            degraded.append(f"vlm:{vlm_out.get('status')}")
        if self.index.size == 0:
            degraded.append("retrieval:no_index")
        elif emb_status.startswith("error"):
            # 检索报错也是"没真正跑起来"，必须入 degraded；
            # 否则换 embed 后端/索引维度不匹配时，跨图规则静默失效而结论看着像全跑通。
            degraded.append(f"retrieval:{emb_status}")
        if emb_status != "skipped" and self.embedder.backend == "phash":
            degraded.append("embed:phash_fallback")

        if degraded:
            for d in degraded:
                log.warning("[degraded] %s —— 该环节未真正跑起来，结论已降级", d)
        else:
            log.info("[degraded] 无（全链路真实跑通）")

        image_id = imageops.md5_file(path)
        log.debug("image_id=%s", image_id)

        return {
            "status": "ok",
            "image": image,
            "image_path": path,
            "image_id": image_id,
            "store_id": store_id,
            "visit_id": visit_id,
            "verdict": verdict,
            "business": business,
            "degraded": degraded,
            "stages": stages,
            "timings": timings,
        }
