# -*- coding: utf-8 -*-
"""Data_Cleaning 评估：锁定测试集 → 模型指标（P/R/F1 + 混淆矩阵 + 弃权率）。

定位
----
- 消费 step6 产出的 sft_test.json（人工签认真值，名单锁在 manifest.split.test_ids），
  对 OpenAI 兼容端点（serving/serve_qwen35.py 或云端网关）逐图推理，出验收指标。
- 判定口径与 audit 识别链路同源：import audit.vlm 的 VLMClient/_normalize/SCENE_WHITELIST，
  场景错误 = scene 枚举不在陈列白名单（drink_shelf/drink_freezer/case_display/endcap）。
- 默认 compensations=[]（微调模型上线口径）；对比原始基座时两边都用同一口径才公平，
  想看现网带补偿的基座表现加 --compensate。

纪律
----
- 测试集只在最终验收时跑；中途调参看训练 val_loss，不得反复刷本脚本看测试集指标。
- 基座 vs 微调各跑一次（--tag 区分），指标差 = 微调收益。
- 弃权（unknown/拍屏/解析失败/服务错误）单列弃权率，绝不静默当负例——与 audit 转人工口径一致。

用法
----
    # 先确认服务在跑：curl http://127.0.0.1:8000/v1/models
    python eval_sft.py --tag baseline --model Qwen3.5-4B                 # 原始基座
    python eval_sft.py --tag round2 --model Qwen3.5-4B                   # 换 merged 重启服务后
    python eval_sft.py --tag round2 --compare outputs/eval/baseline      # 顺带打印对比
    python eval_sft.py --tag smoke --limit 5 --test <任意小json>          # 脚本自检（勿用测试集）
产物：<out>/predictions.csv（逐图明细，断点续评）+ <out>/metrics.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

from PIL import Image

import common

sys.path.insert(0, str(common.AUDIT))
from audit import vlm                                 # noqa: E402
from audit.config import Config                       # noqa: E402
from audit.logutil import get_logger, setup_logging   # noqa: E402

log = get_logger("eval")

DEFAULT_TEST = common.OUTPUTS / "sft" / "sft_test.json"
PRED_COLUMNS = ["image_id", "image_path", "truth_scene", "truth_pos",
                "pred_scene", "pred_pos", "verdict", "status", "raw"]


def load_test(path: Path) -> list:
    """读 sharegpt 测试集 → [{id, image, truth_scene, truth_pos}]。

    真值取自 assistant 问卷答案的 scene 枚举（step6 只收录拿到监督的行，
    scene=unknown 的行视为无真值，计入 no_truth 不参与指标）。
    """
    with open(path, "r", encoding="utf-8") as f:
        samples = json.load(f)
    out = []
    for s in samples:
        img = s["images"][0]
        answer = json.loads(s["messages"][1]["content"])
        scene = str(answer.get("scene", "unknown")).strip().lower()
        out.append({
            "id": Path(img).stem,
            "image": img,
            "truth_scene": scene,
            "truth_pos": None if scene == "unknown" else scene not in vlm.SCENE_WHITELIST,
        })
    return out


def predict_one(client: vlm.VLMClient, item: dict) -> dict:
    """单图推理 → 预测行。verdict ∈ {tp, fp, fn, tn, abstain, no_truth}。"""
    row = {"image_id": item["id"], "image_path": item["image"],
           "truth_scene": item["truth_scene"],
           "truth_pos": "" if item["truth_pos"] is None else int(item["truth_pos"]),
           "pred_scene": "", "pred_pos": "", "verdict": "", "status": "", "raw": ""}
    try:
        im = Image.open(item["image"]).convert("RGB")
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
    # 与 audit 同口径：拍屏/场景不可判 → 不做场景判定（转人工），计弃权。
    if got.get("is_screen") or not got.get("scene_known"):
        row["verdict"] = "abstain"
        return row
    pred_pos = bool(got.get("scene_error"))
    row["pred_pos"] = int(pred_pos)
    if item["truth_pos"] is None:
        row["verdict"] = "no_truth"
        return row
    t, p = item["truth_pos"], pred_pos
    row["verdict"] = {(True, True): "tp", (True, False): "fn",
                      (False, True): "fp", (False, False): "tn"}[(t, p)]
    return row


def compute_metrics(rows: list) -> dict:
    """逐图明细 → 指标。弃权单列，绝不进混淆矩阵。"""
    c = Counter(r["verdict"] for r in rows)
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    judged = tp + fp + fn + tn
    abstain = c["abstain"]

    def prf(tp_, fp_, fn_):
        p = tp_ / (tp_ + fp_) if tp_ + fp_ else 0.0
        r = tp_ / (tp_ + fn_) if tp_ + fn_ else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}

    pos = prf(tp, fp, fn)
    neg = prf(tn, fn, fp)
    return {
        "total": len(rows),
        "judged": judged,
        "abstain": abstain,
        "no_truth": c["no_truth"],
        "abstain_rate": round(abstain / len(rows), 4) if rows else 0.0,
        "coverage": round(judged / len(rows), 4) if rows else 0.0,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "accuracy": round((tp + tn) / judged, 4) if judged else 0.0,
        "scene_error_pos": pos,
        "normal_neg": neg,
        "macro_f1": round((pos["f1"] + neg["f1"]) / 2, 4),
        "status_dist": dict(Counter(r["status"] for r in rows)),
        "pred_scene_dist": dict(Counter(r["pred_scene"] for r in rows if r["pred_scene"])),
    }


def print_metrics(m: dict, tag: str):
    print("=" * 60)
    print(f"[{tag}] 样本 {m['total']} | 可判 {m['judged']} | 弃权 {m['abstain']}"
          f"（{m['abstain_rate']:.1%}）| 无真值 {m['no_truth']}")
    c = m["confusion"]
    print(f"混淆矩阵（行=真值，列=预测）: TP={c['tp']} FN={c['fn']} / FP={c['fp']} TN={c['tn']}")
    print(f"准确率(可判样本): {m['accuracy']:.4f}   macro-F1: {m['macro_f1']:.4f}")
    for name, key in (("场景错误(pos)", "scene_error_pos"), ("正常陈列(neg)", "normal_neg")):
        d = m[key]
        print(f"  {name}: P={d['precision']:.4f} R={d['recall']:.4f} F1={d['f1']:.4f}")


def print_compare(new: dict, old_path: Path):
    old_file = old_path / "metrics.json"
    if not old_file.is_file():
        log.warning("[compare] 找不到 %s，跳过对比", old_file)
        return
    with open(old_file, "r", encoding="utf-8") as f:
        old = json.load(f)
    print("-" * 60)
    print(f"对比基线：{old_path}")
    keys = [("accuracy", "准确率"), ("macro_f1", "macro-F1"),
            ("abstain_rate", "弃权率"), ("coverage", "覆盖率")]
    for k, name in keys:
        print(f"  {name:10s}: {old.get(k, 0):.4f} -> {new.get(k, 0):.4f}"
              f"  ({new.get(k, 0) - old.get(k, 0):+.4f})")
    for cls in ("scene_error_pos", "normal_neg"):
        for k in ("precision", "recall", "f1"):
            a = old.get(cls, {}).get(k, 0)
            b = new.get(cls, {}).get(k, 0)
            print(f"  {cls}.{k:9s}: {a:.4f} -> {b:.4f}  ({b - a:+.4f})")


def main() -> int:
    ap = argparse.ArgumentParser(description="锁定测试集评估（口径与 audit 同源）")
    ap.add_argument("--test", default=str(DEFAULT_TEST), help="测试集 JSON（默认 sft_test.json）")
    ap.add_argument("--tag", required=True, help="本次评估名（产物目录名，如 baseline/round2）")
    ap.add_argument("--out", default=None, help="产物目录（默认 outputs/eval/<tag>）")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Qwen3.5-4B")
    ap.add_argument("--api-key", default="local")
    ap.add_argument("--image-max-side", type=int, default=None,
                    help="缺省读 audit/config.json vlm.image_max_side（与 e2e 臂同源）；显式传参可做 A/B")
    ap.add_argument("--temperature", type=float, default=None,
                    help="缺省读 audit/config.json vlm.temperature（现网 0=贪心，消除采样抖动）")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--delay", type=float, default=0.0, help="逐图间隔秒（云端网关限流用）")
    ap.add_argument("--limit", type=int, default=0, help="只评前 N 张（脚本自检用，勿用于测试集）")
    ap.add_argument("--compensate", action="store_true",
                    help="开启缺陷补偿层（现网基座口径）；默认 [] 为微调模型口径")
    ap.add_argument("--fresh", action="store_true", help="忽略已有明细，全部重评")
    ap.add_argument("--compare", default=None, help="对比另一次评估的产物目录")
    ap.add_argument("--log-level", default="info",
                    choices=["debug", "info", "warning", "error", "quiet"])
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    setup_logging(args.log_level)

    test_path = Path(args.test)
    if not test_path.is_file():
        log.error("[data] 测试集不存在：%s（先跑 step6_build_sft.py）", test_path)
        return 2
    if test_path.parent.name == "sft_gpt_v5":
        ap.error("Round 7 测试集请使用 eval_round7.py，避免误用旧问卷")
    items = load_test(test_path)
    if args.limit > 0:
        items = items[:args.limit]
    out_dir = Path(args.out) if args.out else common.OUTPUTS / "eval" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.csv"

    # 断点续评：已有明细里 verdict 非空的行跳过（服务中断后重跑不重复烧时）
    done = {}
    if pred_path.is_file() and not args.fresh:
        with open(pred_path, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r.get("verdict"):
                    done[r["image_id"]] = r
    todo = [it for it in items if it["id"] not in done]
    log.info("[data] 测试集 %d 张，已评 %d，本次待评 %d → %s",
             len(items), len(done), len(todo), pred_path)

    # 分辨率/温度缺省与 audit 链路同源：只改 config.json 一处，四臂口径一致；CLI 显式传参可覆盖做 A/B。
    vcfg = Config.load().get("vlm", {})
    image_max_side = (args.image_max_side if args.image_max_side is not None
                      else int(vcfg.get("image_max_side", 1024)))
    temperature = (args.temperature if args.temperature is not None
                   else float(vcfg.get("temperature", 0.0)))
    client = vlm.VLMClient({
        "api": "openai", "base_url": args.base_url, "model": args.model,
        "api_key": args.api_key, "timeout": args.timeout,
        "image_max_side": image_max_side, "temperature": temperature,
        "compensations": None if args.compensate else [],
    })
    if todo and not client.available():
        log.error("[api] 端点不可用：%s（先启动 serving 或检查 --base-url）", args.base_url)
        return 2

    rows = list(done.values())
    t0 = time.time()
    for n, it in enumerate(todo, 1):
        row = predict_one(client, it)
        rows.append(row)
        # 逐行 flush：中断不丢已评结果
        with open(pred_path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=PRED_COLUMNS)
            w.writeheader()
            w.writerows(rows)
        log.info("[eval] %d/%d %s truth=%s pred=%s → %s",
                 n, len(todo), it["id"], row["truth_scene"],
                 row["pred_scene"] or "-", row["verdict"])
        if args.delay > 0:
            time.sleep(args.delay)

    metrics = compute_metrics(rows)
    metrics.update({"tag": args.tag, "test_file": str(test_path.resolve()),
                    "model": args.model, "base_url": args.base_url,
                    "compensate": args.compensate,
                    "image_max_side": image_max_side, "temperature": temperature,
                    "prompt_version": vlm.PROMPT_VERSION,
                    "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "elapsed_seconds": round(time.time() - t0, 1)})
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print_metrics(metrics, args.tag)
    print(f"明细: {pred_path}\n指标: {out_dir / 'metrics.json'}")
    if args.compare:
        print_compare(metrics, Path(args.compare))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())