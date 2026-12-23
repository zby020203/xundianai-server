# -*- coding: utf-8 -*-
"""Data_Cleaning 对比评估编排：VLM 微调前后 + 端到端级联（B 预筛 + A VLM）微调前后。

四个实验臂（同一锁定测试集 sft_test.json，真值=人工签认 scene 枚举）
------------------------------------------------------------------
  vlm_base    : VLM 基座（4bit serving），compensations=[]，无预筛
  vlm_round3  : VLM round3 merged（4bit serving），compensations=[]，无预筛
  e2e_before  : 级联前臂 = DINOv2 预筛头未训（head_path 空，全放行）+ VLM 基座，
                compensations=现网生产口径（config.json 当前值）
  e2e_after   : 级联后臂 = DINOv2 预筛头已训（heads.npz）+ VLM round3 merged，
                compensations=[]（微调上线口径）
两臂 detector 均保持架构关闭、embedder/索引相同（非实验变量）。

round4 复评口径（2026-12-11，取代 compare_round3 作为交付依据）
------------------------------------------------------------------
- 预筛头换为 20261211_scene_error_dinov2：训练池已按内容组（md5 相同 ∪ dHash<=6）
  排除锁定测试集，杜绝 B 头见过测试图致级联指标虚高；旧头 20261209 保留不动。
- VLM 推理参数（temperature/image_max_side）与预筛阈值均读 audit/config.json：
  temperature=0 贪心，消除采样抖动；四臂同源，调参只改 config.json 一处。
- compare_round3 目录保留为历史记录（旧头+temperature=0.1），不得与新口径混比。

round5 四类口径（2026-12-16，--merged/--heads/--test 传 round5 产物）
------------------------------------------------------------------
- 预筛头换为四类头（scene_error/depth_insufficient/empty_bottle/screen，C=0.01），
  评估时 prescreen.categories 与 enabled_categories 均按头文件实际类别接线；两臂启用同一组
  类别，前臂（头未训=全放行+基座 VLM）也能出四类指标，差值只来自两个模型是否微调。
- 真值取自 sft_test.json 答案：scene 枚举、depth(yes/no/unknown)、empty_bottle_count
  (>=1 正 / 0 负 / -1 未监督)、is_screen；未监督的行该类记 no_truth。
- 指标：场景错误口径（verdict 列）原样保留，另按类别输出 per_class（tp/fp/fn/tn + P/R/F1）。
  级联判负规则逐类同理：预筛排除=各级均判负；VLM ok 且该类可判且未命中=判负；其余弃权。

口径
----
- 场景错误 = scene 枚举不在陈列白名单（与 eval_sft/audit 同源）。
- VLM 单模型：复用 eval_sft.predict_one（弃权单列，绝不静默当负例）。
- 端到端：级联最终主张映射为场景判定——
    label_all 含"场景错误" → pos；
    预筛排除（级联主张正常）或 VLM ok 且 scene 白名单且非拍屏 → neg；
    其余（转人工/VLM 失败/场景不可判）→ abstain。
- 计时：VLM 相位逐图 judge 墙钟；端到端复用 pipeline.run 自带分阶段 timings。

产物（文件夹管理：全部收敛在一个对比目录内）
------------------------------------------
  outputs/eval/compare_round4/
    report.md            ← 汇总文档（四臂指标/差值/分阶段耗时/口径声明）
    run.pid              ← 后台进程号（kill 用）
    vlm_base/ vlm_round3/ e2e_before/ e2e_after/
      predictions.csv    ← 逐图明细（断点续评）
      metrics.json       ← 指标 + 延迟统计 + 臂配置
      timings.csv        ← 逐图耗时（端到端含分阶段）

用法
----
  python eval_compare.py --preflight-only   # 自检：探活+样图 judge+级联单图（不碰测试集）
  python eval_compare.py                    # 正式四臂（约 2.5h，后台跑见 README 步骤）
  python eval_compare.py --only vlm         # 只跑 VLM 两臂
  python eval_compare.py --report-only      # 从已有产物重新生成 report.md
纪律：测试集每模型只跑一次；本脚本即验收运行，出数后不得为调参重刷（--fresh 慎用）。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

from PIL import Image

import common

sys.path.insert(0, str(common.AUDIT))
from audit import vlm                                   # noqa: E402
from audit.config import Config                         # noqa: E402
from audit.logutil import get_logger, setup_logging     # noqa: E402
from audit.pipeline import Pipeline                     # noqa: E402

import eval_sft                                         # noqa: E402  复用同源口径

log = get_logger("compare")

REPO = common.ROOT.parent
BASE_MODEL = REPO / "model" / "Qwen3.5-4B"
MERGED = REPO / "finetune_runs" / "20261210_round3_scene_qwen35" / "merged"
HEADS = REPO / "finetune_runs" / "20261211_scene_error_dinov2" / "heads.npz"
START_SH = REPO / "serving" / "start_server.sh"
BASE_URL = "http://127.0.0.1:8000/v1"
OUT_ROOT = common.OUTPUTS / "eval" / "compare_round4"
SANITY_IMAGE = REPO / "test.png"

# 四类：头权重类别名 → 链路标签名（fusion.RULE_TO_LABEL 同源）
CAT_LABEL = {"scene_error": "场景错误", "depth_insufficient": "纵深不足",
             "empty_bottle": "空瓶", "screen": "套拍-相似图"}
CAT_ORDER = ["scene", "depth", "empty", "screen"]        # 行内简写列 v_<简写>
CAT_SHORT = {"scene_error": "scene", "depth_insufficient": "depth",
             "empty_bottle": "empty", "screen": "screen"}

VLM_COLUMNS = eval_sft.PRED_COLUMNS + ["latency_s"] + ["v_" + c for c in CAT_ORDER]
E2E_COLUMNS = ["image_id", "image_path", "truth_scene", "truth_pos",
               "pred_scene", "pred_pos", "verdict", "status",
               "label_main", "label_all", "route", "confidence", "degraded", "latency_s"] + \
              ["v_" + c for c in CAT_ORDER]
STAGE_KEYS = ["quality", "prescreen", "detect", "retrieval", "vlm", "total"]


# ---------------------------------------------------------------- 基础设施

def sh(cmd: list) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True)


def stop_serving():
    sh(["pkill", "-f", "serve_qwen35.py"])
    time.sleep(3)


def start_serving(model_path: Path | None):
    """重启 4bit serving 并探活。model_path=None 为原始基座。"""
    stop_serving()
    cmd = ["bash", str(START_SH), "--load-4bit"]
    if model_path is not None:
        cmd += ["--model-path", str(model_path)]
    r = sh(cmd)
    log.info("[serving] %s", (r.stdout or r.stderr).strip())
    deadline = time.time() + 240
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(BASE_URL + "/models", timeout=5) as resp:
                if resp.status == 200:
                    log.info("[serving] 探活通过：%s", model_path or BASE_MODEL)
                    return
        except Exception:
            pass
        time.sleep(5)
    raise RuntimeError(f"serving 240s 内未就绪，查 {REPO / 'serving' / 'server.log'}")


def _vlm_client() -> vlm.VLMClient:
    """VLM 单模型臂客户端：image_max_side/temperature 与 e2e 臂同读 audit/config.json。

    不再硬编码：调参只改 config.json 一处，VLM 单模型两臂与 e2e 两臂口径天然一致。
    """
    vcfg = Config.load().get("vlm", {})
    return vlm.VLMClient({"api": "openai", "base_url": BASE_URL, "model": "Qwen3.5-4B",
                          "api_key": "local", "timeout": 300,
                          "image_max_side": int(vcfg.get("image_max_side", 1024)),
                          "temperature": float(vcfg.get("temperature", 0.0)),
                          "compensations": []})


def judge_sanity() -> dict:
    """样图（非测试集）judge 一次，确认服务与输出格式正常。"""
    client = _vlm_client()
    im = Image.open(SANITY_IMAGE).convert("RGB")
    got = client.judge(im)
    if got.get("status") != "ok":
        raise RuntimeError(f"样图 judge 失败：{got}")
    log.info("[sanity] 样图 judge ok：scene=%s", got.get("scene"))
    return got


def store_of_image(manifest: Path) -> dict:
    """stem → store_id（manifest 来源 CSV 的 hash image_id 桥接 master 台账）。"""
    man = json.load(open(manifest, encoding="utf-8"))
    rows = common.read_csv(Path(man["sources"][0]))
    h2s = {r["image_id"]: Path(r["canonical_path"]).stem
           for r in rows if r.get("canonical_path")}
    master = {r["image_id"]: (r.get("store_id") or "").strip()
              for r in common.read_master() if r.get("image_id")}
    return {stem: master.get(h, "") for h, stem in h2s.items()}


def pct(vals: list, q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return round(s[k], 3)


def latency_stats(vals: list) -> dict:
    return {"mean": round(sum(vals) / len(vals), 3) if vals else 0.0,
            "p50": pct(vals, 0.5), "p95": pct(vals, 0.95),
            "total_s": round(sum(vals), 1)}


def read_done(pred_path: Path, fresh: bool) -> dict:
    done = {}
    if pred_path.is_file() and not fresh:
        with open(pred_path, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r.get("verdict"):
                    done[r["image_id"]] = r
    return done


def flush_rows(pred_path: Path, columns: list, rows: list):
    with open(pred_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- 四类真值/预测/指标

def load_truth_all(items: list, test_path: Path) -> list:
    """给 eval_sft.load_test 的条目补三类真值：truth_depth / truth_empty / truth_screen（None=无真值）。"""
    with open(test_path, "r", encoding="utf-8") as f:
        samples = json.load(f)
    by_id = {Path(s["images"][0]).stem: json.loads(s["messages"][1]["content"]) for s in samples}
    for it in items:
        a = by_id.get(it["id"], {})
        depth = str(a.get("depth", "unknown")).strip().lower()
        it["truth_depth"] = None if depth == "unknown" else depth == "no"
        try:
            cnt = int(a.get("empty_bottle_count", -1))
        except (TypeError, ValueError):
            cnt = -1
        it["truth_empty"] = None if cnt < 0 else cnt >= 1
        it["truth_screen"] = bool(a.get("is_screen", False))
    return items


def head_categories(head_path: Path) -> list:
    """头文件实际包含的类别（<cat>_weight 键），按 CAT_SHORT 顺序。"""
    import numpy as np
    z = np.load(head_path)
    cats = {k[:-len("_weight")] for k in z.files if k.endswith("_weight")}
    return [c for c in CAT_SHORT if c in cats]


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}


def judge_row(truth, pred) -> str:
    """单类判定：truth/pred 为 bool 或 None（None=无真值/弃权）。"""
    if pred is None:
        return "abstain"
    if truth is None:
        return "no_truth"
    return {(True, True): "tp", (True, False): "fn",
            (False, True): "fp", (False, False): "tn"}[(truth, pred)]


def per_class_metrics(rows: list) -> dict:
    """按 v_<简写> 列出各类混淆矩阵 + P/R/F1（弃权/无真值单列）。"""
    out = {}
    for short in CAT_ORDER:
        c = Counter(str(r.get("v_" + short, "")) for r in rows)
        pos = prf(c["tp"], c["fp"], c["fn"])
        out[short] = {"tp": c["tp"], "fp": c["fp"], "fn": c["fn"], "tn": c["tn"],
                      "abstain": c["abstain"], "no_truth": c["no_truth"], **pos}
    return out


def class_preds_from_vlm(got: dict) -> dict:
    """VLM 单次输出 → 各类预测（True/False/None 弃权）。scene 列沿用 eval_sft 口径。"""
    if got.get("status") != "ok":
        return {s: None for s in CAT_ORDER}
    screen = bool(got.get("is_screen"))
    scene = (None if (screen or not got.get("scene_known"))
             else bool(got.get("scene_error")))
    depth_raw = str(got.get("depth", "unknown")).strip().lower()
    depth = None if depth_raw not in ("yes", "no") else depth_raw == "no"
    try:
        cnt = int(got.get("empty_bottle_count", -1))
    except (TypeError, ValueError):
        cnt = -1
    empty = None if cnt < 0 else cnt >= 1
    return {"scene": scene, "depth": depth, "empty": empty, "screen": screen}


def vlm_predict_all(client: vlm.VLMClient, it: dict) -> dict:
    """VLM 单模型臂单图：场景列与 eval_sft.predict_one 同口径，另出四类 v_ 列。"""
    row = {"image_id": it["id"], "image_path": it["image"],
           "truth_scene": it["truth_scene"],
           "truth_pos": "" if it["truth_pos"] is None else int(it["truth_pos"]),
           "pred_scene": "", "pred_pos": "", "verdict": "", "status": "", "raw": ""}
    row.update({"v_" + s: "" for s in CAT_ORDER})
    try:
        im = Image.open(it["image"]).convert("RGB")
    except Exception as e:
        row.update(status="image_error", verdict="abstain", raw=str(e)[:200])
        return row
    got = client.judge(im)
    row["status"] = str(got.get("status", "error"))
    row["raw"] = str(got.get("raw", ""))[:200]
    if row["status"] != "ok":
        row["verdict"] = "abstain"
        return row
    row["pred_scene"] = str(got.get("scene", "unknown"))
    preds = class_preds_from_vlm(got)
    row["v_depth"] = judge_row(it.get("truth_depth"), preds["depth"])
    row["v_empty"] = judge_row(it.get("truth_empty"), preds["empty"])
    row["v_screen"] = judge_row(it.get("truth_screen"), preds["screen"])
    row["v_scene"] = judge_row(it["truth_pos"], preds["scene"])
    if preds["scene"] is None:
        row["verdict"] = "abstain"
        return row
    row["pred_pos"] = int(preds["scene"])
    row["verdict"] = row["v_scene"] if it["truth_pos"] is not None else "no_truth"
    return row


# ---------------------------------------------------------------- VLM 单模型相位

def run_vlm_phase(tag: str, items: list, out_dir: Path, fresh: bool):
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.csv"
    done = read_done(pred_path, fresh)
    todo = [it for it in items if it["id"] not in done]
    log.info("[%s] 测试集 %d 张，已评 %d，待评 %d", tag, len(items), len(done), len(todo))
    client = _vlm_client()
    rows = list(done.values())
    for n, it in enumerate(todo, 1):
        t = time.perf_counter()
        row = vlm_predict_all(client, it)
        row["latency_s"] = round(time.perf_counter() - t, 3)
        rows.append(row)
        flush_rows(pred_path, VLM_COLUMNS, rows)
        log.info("[%s] %d/%d %s truth=%s pred=%s → %s (%.1fs)",
                 tag, n, len(todo), it["id"], row["truth_scene"],
                 row["pred_scene"] or "-", row["verdict"], row["latency_s"])
    lat = [float(r["latency_s"]) for r in rows if r.get("latency_s")]
    metrics = eval_sft.compute_metrics(rows)
    metrics.update({"tag": tag, "arm": "VLM 单模型（compensations=[]，4bit serving）",
                    "per_class": per_class_metrics(rows),
                    "image_max_side": client.image_max_side, "temperature": client.temperature,
                    "latency_s": latency_stats(lat),
                    "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "prompt_version": vlm.PROMPT_VERSION})
    json.dump(metrics, open(out_dir / "metrics.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    with open(out_dir / "timings.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "latency_s"])
        w.writerows([[r["image_id"], r.get("latency_s", "")] for r in rows])
    eval_sft.print_metrics(metrics, tag)
    return metrics


# ---------------------------------------------------------------- 端到端相位

def make_pipeline(arm: str, cats: list | None = None, *, business: bool = False, round7: bool = False) -> Pipeline:
    cfg = Config.load()
    if round7:
        if not business or arm != "after":
            raise ValueError("Round 7 仅用于新版稽查，请使用 eval_round7.py 做锁定集评估")
        cfg.raw.setdefault("business", {}).update(enabled=True, mode="round7")
    if not business or arm != "after":
        cfg.raw.setdefault("business", {})["enabled"] = False  # 历史视觉对比不加第二轮
    if arm == "before":
        cfg.raw["prescreen"]["head_path"] = ""           # 未训头：全放行
        # compensations 保持 config.json 现网生产值
    else:
        cfg.raw["prescreen"]["head_path"] = str(HEADS)   # 已训头
        cfg.raw["vlm"]["compensations"] = []             # 微调上线口径
    if cats:
        # 四类头：预筛类别与链路启用类别按头文件接线；两臂同设，差值只来自模型是否微调
        cfg.raw["prescreen"]["categories"] = list(cats)
        cfg.raw["enabled_categories"] = [CAT_LABEL[c] for c in cats]
    cfg.raw["detector"]["enabled"] = False               # 架构关闭，两臂一致
    return Pipeline(cfg=cfg)


def e2e_row(pipe: Pipeline, it: dict, store_id: str) -> tuple:
    t = time.perf_counter()
    res = pipe.run(it["image"], store_id=store_id or None)
    latency = round(time.perf_counter() - t, 3)
    row = {"image_id": it["id"], "image_path": it["image"],
           "truth_scene": it["truth_scene"],
           "truth_pos": "" if it["truth_pos"] is None else int(it["truth_pos"]),
           "pred_scene": "", "pred_pos": "", "verdict": "", "status": "",
           "label_main": "", "route": "", "confidence": "", "degraded": "",
           "latency_s": latency}
    timings = {}
    row.update({"v_" + s: "abstain" for s in CAT_ORDER})
    if res.get("status") != "ok":
        row.update(status="pipeline_error", verdict="abstain",
                   degraded=str(res.get("error", ""))[:200])
        return row, timings
    verdict = res["verdict"]
    vlm_out = res["stages"].get("vlm", {})
    row["status"] = str(vlm_out.get("status", ""))
    row["pred_scene"] = str(vlm_out.get("scene", ""))
    row["label_main"] = str(verdict.get("label_main", ""))
    row["label_all"] = ";".join(verdict.get("label_all") or [])
    row["route"] = str(verdict.get("route", ""))
    row["confidence"] = verdict.get("confidence", "")
    row["degraded"] = ";".join(res.get("degraded", []))
    timings = {k: res.get("timings", {}).get(k, "") for k in STAGE_KEYS}
    scene_hit = "场景错误" in (verdict.get("label_all") or [])
    filtered = row["status"] == "prescreen_filtered"
    # 四类逐类预测：预筛排除=链路主张各类正常；VLM ok 时命中标签=正、可判未命中=负；其余弃权
    labels = set(verdict.get("label_all") or [])
    preds = class_preds_from_vlm(vlm_out)
    if filtered:
        preds = {s: False for s in CAT_ORDER}
    for short, lab in (("depth", "纵深不足"), ("empty", "空瓶"), ("screen", "套拍-相似图")):
        if preds[short] is not None and lab in labels:
            preds[short] = True
    row["v_depth"] = judge_row(it.get("truth_depth"), preds["depth"])
    row["v_empty"] = judge_row(it.get("truth_empty"), preds["empty"])
    row["v_screen"] = judge_row(it.get("truth_screen"), preds["screen"])
    if scene_hit or filtered:
        row["v_scene"] = judge_row(it["truth_pos"], True if scene_hit else False)
    if scene_hit:
        pred_pos = True
    elif filtered:
        pred_pos = False                       # 预筛排除 = 级联主张正常
    elif row["status"] == "ok" and vlm_out.get("scene_known") and not vlm_out.get("is_screen"):
        pred_pos = False
    else:
        row["verdict"] = "abstain"             # 转人工/失败/不可判 → 弃权
        row["v_scene"] = "abstain" if it["truth_pos"] is not None else "no_truth"
        return row, timings
    row["pred_pos"] = int(pred_pos)
    row["v_scene"] = judge_row(it["truth_pos"], pred_pos)
    if it["truth_pos"] is None:
        row["verdict"] = "no_truth"
        return row, timings
    t_, p_ = it["truth_pos"], pred_pos
    row["verdict"] = {(True, True): "tp", (True, False): "fn",
                      (False, True): "fp", (False, False): "tn"}[(t_, p_)]
    return row, timings


def run_e2e_phase(tag: str, arm: str, items: list, out_dir: Path,
                  fresh: bool, stores: dict, cats: list | None = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.csv"
    done = read_done(pred_path, fresh)
    todo = [it for it in items if it["id"] not in done]
    log.info("[%s] 测试集 %d 张，已评 %d，待评 %d", tag, len(items), len(done), len(todo))
    pipe = make_pipeline(arm, cats)
    rows = list(done.values())
    trows = []
    for n, it in enumerate(todo, 1):
        row, timings = e2e_row(pipe, it, stores.get(it["id"], ""))
        rows.append(row)
        trows.append([it["id"]] + [timings.get(k, "") for k in STAGE_KEYS])
        flush_rows(pred_path, E2E_COLUMNS, rows)
        log.info("[%s] %d/%d %s truth=%s label=%s route=%s → %s (%.1fs)",
                 tag, n, len(todo), it["id"], row["truth_scene"],
                 row["label_main"] or "-", row["route"] or "-",
                 row["verdict"], row["latency_s"])
    lat = [float(r["latency_s"]) for r in rows if r.get("latency_s")]
    cfg = Config.load()
    metrics = eval_sft.compute_metrics(rows)
    metrics.update({"tag": tag,
                    "per_class": per_class_metrics(rows),
                    "arm": ("级联前臂：预筛头未训(全放行)+VLM基座，compensations=现网"
                            if arm == "before" else
                            f"级联后臂：预筛头已训({HEADS.parent.name})+VLM {MERGED.parent.name} merged，compensations=[]"),
                    "heads": str(HEADS) if arm == "after" else "",
                    "prescreen_threshold": float(cfg.get("prescreen.threshold", 0.5)),
                    "image_max_side": int(cfg.get("vlm.image_max_side", 1024)),
                    "temperature": float(cfg.get("vlm.temperature", 0.0)),
                    "latency_s": latency_stats(lat),
                    "route_dist": dict(Counter(r.get("route", "") for r in rows)),
                    "degraded_dist": dict(Counter(d for r in rows
                                                  for d in str(r.get("degraded", "")).split(";") if d)),
                    "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "prompt_version": vlm.PROMPT_VERSION})
    json.dump(metrics, open(out_dir / "metrics.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    # timings.csv：续评时旧行耗时从 predictions 无法恢复阶段值，仅记本次新评行+已有文件合并
    tp = out_dir / "timings.csv"
    old = {}
    if tp.is_file() and not fresh:
        with open(tp, "r", encoding="utf-8", newline="") as f:
            rd = csv.reader(f)
            next(rd, None)
            for r in rd:
                if r:
                    old[r[0]] = r
    for r in trows:
        old[r[0]] = r
    with open(tp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id"] + STAGE_KEYS)
        w.writerows([old[i["id"]] for i in items if i["id"] in old])
    eval_sft.print_metrics(metrics, tag)
    return metrics


# ---------------------------------------------------------------- 报告

def _cmp_table(new: dict, old: dict) -> list:
    lines = ["| 指标 | 前 | 后 | 差值 |", "|---|---|---|---|"]
    for k, name in [("accuracy", "准确率(可判)"), ("macro_f1", "macro-F1"),
                    ("abstain_rate", "弃权率"), ("coverage", "覆盖率")]:
        a, b = old.get(k, 0), new.get(k, 0)
        lines.append(f"| {name} | {a:.4f} | {b:.4f} | {b - a:+.4f} |")
    for cls, cname in [("scene_error_pos", "场景错误pos"), ("normal_neg", "正常neg")]:
        for k in ("precision", "recall", "f1"):
            a = old.get(cls, {}).get(k, 0)
            b = new.get(cls, {}).get(k, 0)
            lines.append(f"| {cname}.{k} | {a:.4f} | {b:.4f} | {b - a:+.4f} |")
    return lines


def _class_table(new: dict, old: dict) -> list:
    """四类逐类前后对比（per_class）。"""
    lines = ["| 类别 | 前 TP/FN/FP/TN | 前 P / R / F1 | 后 TP/FN/FP/TN | 后 P / R / F1 | R 差值 |",
             "|---|---|---|---|---|---|"]
    names = {"scene": "场景错误", "depth": "纵深不足", "empty": "空瓶", "screen": "拍屏"}
    for c in CAT_ORDER:
        a = (old.get("per_class") or {}).get(c)
        b = (new.get("per_class") or {}).get(c)
        if not a or not b:
            lines.append(f"| {names[c]} | - | - | - | - | - |")
            continue
        cm = lambda d: f"{d['tp']}/{d['fn']}/{d['fp']}/{d['tn']}"
        pr = lambda d: f"{d['precision']:.3f} / {d['recall']:.3f} / {d['f1']:.3f}"
        lines.append(f"| {names[c]} | {cm(a)} | {pr(a)} | {cm(b)} | {pr(b)} | "
                     f"{b['recall'] - a['recall']:+.3f} |")
    lines.append("")
    lines.append("（行顺序：TP/FN/FP/TN；弃权与无真值行不计入，详见 metrics.json per_class）")
    return lines


def _stage_table(out_dir: Path) -> list:
    lines = ["| 阶段 | 前臂 mean/p50/p95 (s) | 后臂 mean/p50/p95 (s) |", "|---|---|---|"]
    data = {}
    for tag in ("e2e_before", "e2e_after"):
        tp = out_dir / tag / "timings.csv"
        cols = {k: [] for k in STAGE_KEYS}
        if tp.is_file():
            with open(tp, "r", encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    for k in STAGE_KEYS:
                        try:
                            cols[k].append(float(r[k]))
                        except (TypeError, ValueError, KeyError):
                            pass
        data[tag] = cols
    for k in STAGE_KEYS:
        cells = []
        for tag in ("e2e_before", "e2e_after"):
            v = data[tag][k]
            st = latency_stats(v)
            cells.append(f"{st['mean']:.2f}/{st['p50']:.2f}/{st['p95']:.2f}" if v else "-")
        lines.append(f"| {k} | {cells[0]} | {cells[1]} |")
    return lines


def generate_report(out_dir: Path, manifest: Path | None = None):
    m = {}
    ft_tag = "vlm_ft" if (out_dir / "vlm_ft").is_dir() else "vlm_round3"
    for tag in ("vlm_base", ft_tag, "e2e_before", "e2e_after"):
        p = out_dir / tag / "metrics.json"
        if p.is_file():
            m[tag] = json.load(open(p, encoding="utf-8"))
    man = json.load(open(manifest or (common.OUTPUTS / "sft" / "manifest.json"), encoding="utf-8"))
    L = []
    cfg = Config.load()
    L.append(f"# 微调前后对比评估报告（{MERGED.parent.name}）")
    L.append("")
    L.append(f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")
    L.append(f"- 测试集：{man.get('test_samples')} 张（manifest={manifest}，内容组切分 v2，"
             f"锁定于 {man.get('split', {}).get('locked_at')}）")
    L.append(f"- 问卷版本：{vlm.PROMPT_VERSION}；VLM 推理：4bit NF4 serving（两臂同口径）")
    L.append(f"- 推理参数（读自 audit/config.json，四臂同源）：temperature={cfg.get('vlm.temperature')}，"
             f"image_max_side={cfg.get('vlm.image_max_side')}；预筛阈值={cfg.get('prescreen.threshold')}")
    L.append(f"- e2e_after 预筛头：{HEADS.parent.name}（训练池已按内容组排除锁定测试集）")
    L.append("")
    L.append("## 实验臂配置")
    L.append("")
    L.append("| 臂 | CV 预筛（DINOv2） | VLM | compensations |")
    L.append("|---|---|---|---|")
    L.append("| vlm_base | 不参与 | 原始基座 | [] |")
    L.append(f"| {ft_tag} | 不参与 | {MERGED.parent.name} merged | [] |")
    L.append("| e2e_before | 头未训（head_path 空，全放行） | 原始基座 | 现网生产值 |")
    L.append(f"| e2e_after | 头已训（{HEADS.parent.name}，已排测试集） | {MERGED.parent.name} merged | [] |")
    L.append("")
    L.append("detector 两臂均架构关闭；embedder/检索索引两臂相同（非实验变量）。")
    L.append("")
    if "vlm_base" in m and ft_tag in m:
        L.append("## 1. VLM 单模型对比（纯模型收益，两臂 compensations=[]）")
        L.append("")
        L += _cmp_table(m[ft_tag], m["vlm_base"])
        L.append("")
        L += _class_table(m[ft_tag], m["vlm_base"])
        for tag in ("vlm_base", ft_tag):
            st = m[tag].get("latency_s", {})
            L.append(f"- {tag} 单图延迟：mean {st.get('mean')}s / p50 {st.get('p50')}s / "
                     f"p95 {st.get('p95')}s，总耗时 {st.get('total_s')}s")
        L.append("")
    if "e2e_before" in m and "e2e_after" in m:
        L.append("## 2. 端到端级联对比（B 预筛 + A VLM，交付口径）")
        L.append("")
        L += _cmp_table(m["e2e_after"], m["e2e_before"])
        L.append("")
        L += _class_table(m["e2e_after"], m["e2e_before"])
        L.append("### 分阶段耗时（mean/p50/p95，秒）")
        L.append("")
        L += _stage_table(out_dir)
        L.append("")
        for tag in ("e2e_before", "e2e_after"):
            st = m[tag].get("latency_s", {})
            L.append(f"- {tag} 单图总延迟：mean {st.get('mean')}s / p50 {st.get('p50')}s / "
                     f"p95 {st.get('p95')}s，总耗时 {st.get('total_s')}s")
            L.append(f"- {tag} route 分布：{m[tag].get('route_dist')}")
            L.append(f"- {tag} degraded 分布：{m[tag].get('degraded_dist')}")
        L.append("")
    L.append("## 口径声明")
    L.append("")
    L.append("- 场景错误 = scene 枚举不在陈列白名单（drink_shelf/drink_freezer/case_display/endcap）。")
    L.append("- 弃权（unknown/拍屏/解析失败/服务错误/转人工）单列弃权率，不进混淆矩阵。")
    L.append("- 端到端判负规则：预筛排除=级联主张正常；VLM ok 且白名单且非拍屏=正常；其余弃权。")
    L.append("- 端到端前臂 compensations 为现网生产值、后臂为 []，差值含'移除补偿层'的交付变化。")
    L.append("- 四类 per_class：预筛排除=各类判负；VLM ok 且该类可判且未命中=判负；不可判/失败=弃权；"
             "空瓶/纵深未监督行记 no_truth 不进混淆矩阵。")
    L.append("- e2e_after 预筛头训练池已按内容组排除锁定测试集（md5 相同 ∪ dHash<=6），预筛环节无泄露。")
    L.append("- 测试集每模型只跑一次；本报告即验收依据，调参不得重刷。")
    L.append("")
    L.append("## 产物清单")
    L.append("")
    for tag in ("vlm_base", ft_tag, "e2e_before", "e2e_after"):
        L.append(f"- {tag}/：predictions.csv（逐图明细）+ metrics.json + timings.csv")
    (out_dir / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("[report] 已生成 %s", out_dir / "report.md")


# ---------------------------------------------------------------- 主流程

def preflight(cats: list | None = None):
    """不碰测试集的链路自检：serving 探活 + 样图 judge + 级联两臂各跑样图一张。"""
    if not MERGED.joinpath("config.json").is_file():
        raise RuntimeError(f"merged 不存在：{MERGED}（先跑 merge.yaml export）")
    if not HEADS.is_file():
        raise RuntimeError(f"预筛头权重不存在：{HEADS}")
    start_serving(None)
    judge_sanity()
    for arm in ("before", "after"):
        # 两臂 VLM 不同：自检也要各自换成对应模型，否则 after 臂实际跑的是基座
        start_serving(None if arm == "before" else MERGED)
        pipe = make_pipeline(arm, cats)
        res = pipe.run(str(SANITY_IMAGE))
        log.info("[preflight:%s] status=%s label=%s degraded=%s timings=%s",
                 arm, res.get("status"), res.get("verdict", {}).get("label_main"),
                 res.get("degraded"), res.get("timings"))
    stop_serving()
    log.info("[preflight] 全部通过，服务已停止（正式运行会自行启动）")


def main() -> int:
    ap = argparse.ArgumentParser(description="VLM/端到端 微调前后对比评估编排")
    ap.add_argument("--test", default=str(eval_sft.DEFAULT_TEST))
    ap.add_argument("--out", default=str(OUT_ROOT))
    ap.add_argument("--merged", default=None,
                    help="微调后完整 HF 权重目录（缺省 round3 merged）")
    ap.add_argument("--heads", default=None,
                    help="e2e_after 预筛头 heads.npz（缺省 round4 单类头）；多类头自动接线四类")
    ap.add_argument("--limit", type=int, default=0, help="只评前 N 张（自检用，正式验收勿加）")
    ap.add_argument("--fresh", action="store_true", help="忽略已有明细全部重评（慎用）")
    ap.add_argument("--only", choices=["all", "vlm", "e2e"], default="all")
    ap.add_argument("--report-only", action="store_true", help="只从已有产物生成 report.md")
    ap.add_argument("--preflight-only", action="store_true", help="只做链路自检，不碰测试集")
    ap.add_argument("--log-level", default="info",
                    choices=["debug", "info", "warning", "error", "quiet"])
    args = ap.parse_args()
    global MERGED, HEADS
    if args.merged:
        MERGED = Path(args.merged)
    if args.heads:
        HEADS = Path(args.heads)
    # 测试集同目录的 manifest 即其血统台账（store 映射与报告都从它取）
    manifest = Path(args.test).parent / "manifest.json"
    if not manifest.is_file():
        manifest = common.OUTPUTS / "sft" / "manifest.json"
    cats = head_categories(HEADS) if HEADS.is_file() else None
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    setup_logging(args.log_level)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.preflight_only:
        preflight(cats)
        return 0
    if args.report_only:
        generate_report(out_dir, manifest)
        return 0

    if not MERGED.joinpath("config.json").is_file():
        log.error("[pre] merged 不存在：%s（先跑 round3/merge.yaml export）", MERGED)
        return 2
    if not HEADS.is_file():
        log.error("[pre] 预筛头权重不存在：%s", HEADS)
        return 2
    if sh(["pgrep", "-f", "llamafactory-cli train"]).returncode == 0:
        log.error("[pre] 检测到训练进程在跑，评估与训练不得并行（8GB 显存）")
        return 2
    (out_dir / "run.pid").write_text(str(os.getpid()), encoding="utf-8")

    items = load_truth_all(eval_sft.load_test(Path(args.test)), Path(args.test))
    if args.limit > 0:
        items = items[:args.limit]
    stores = store_of_image(manifest)
    log.info("[pre] 测试集 %d 张 | store 映射 %d 条 | 预筛类别 %s | 产物目录 %s",
             len(items), len(stores), cats, out_dir)
    ft_tag = "vlm_ft" if cats and len(cats) > 1 else "vlm_round3"

    t0 = time.time()
    try:
        if args.only in ("all", "vlm"):
            start_serving(None)
            judge_sanity()
            run_vlm_phase("vlm_base", items, out_dir / "vlm_base", args.fresh)
        if args.only in ("all", "e2e"):
            if args.only == "e2e":
                start_serving(None)
                judge_sanity()
            run_e2e_phase("e2e_before", "before", items, out_dir / "e2e_before",
                          args.fresh, stores, cats)
        if args.only in ("all", "vlm"):
            start_serving(MERGED)
            judge_sanity()
            run_vlm_phase(ft_tag, items, out_dir / ft_tag, args.fresh)
        if args.only in ("all", "e2e"):
            if args.only == "e2e":
                start_serving(MERGED)
                judge_sanity()
            run_e2e_phase("e2e_after", "after", items, out_dir / "e2e_after",
                          args.fresh, stores, cats)
    finally:
        generate_report(out_dir, manifest)
    log.info("[done] 四臂完成，总耗时 %.1f 分钟；报告：%s",
             (time.time() - t0) / 60, out_dir / "report.md")
    log.info("[done] serving 保持 %s merged 4bit 常驻（验收通过即上线口径）", MERGED.parent.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())