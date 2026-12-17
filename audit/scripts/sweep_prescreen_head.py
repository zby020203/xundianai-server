# -*- coding: utf-8 -*-
"""模型 B 超参扫描：一次跑多个正则强度 C，同卷对比 val 指标，产出汇总表。

原理：训练一次只吃一个 --C（凸问题几秒收敛），本脚本把"循环跑多次再人肉比"
固化成一条命令——**特征只提一次**（全程复用同一份缓存/内存），每个 C 只重训
线性头，且同 seed / 同 store 分组切分 → 各 C 评的是同一批 val 图，差异只来自 C。

实现：直接 import train_prescreen_head 的 load_rows/store_map/extract_features/
train_one，与训头脚本口径完全同源，不复制任何训练逻辑。

用法：
    # 常规：扫默认网格（自动复用既有 *_<类>_dinov2/features.npz 缓存）
    python sweep_prescreen_head.py --csv <wash.csv> --category scene_error

    # 自定义网格 / 阈值 / 输出目录
    python sweep_prescreen_head.py --csv <wash.csv> --category scene_error \
        --Cs 0.03,0.3,1,3,10 --out finetune_runs/round1_sweep

    # 没有特征缓存时：现提一次（耗时同训头脚本），缓存落 <out>/features.npz
产物（默认 finetune_runs/<YYYYMMDD>_<类别>_sweep/）：
    features.npz           ← 仅当无现成缓存可复用时才生成
    C0.01/  C0.1/ C1/ ...  ← 每个 C 一个子目录：heads.npz + meta.json（同训头格式）
    sweep_summary.json     ← 汇总表：各 C 的 val 指标 + 按 F1 推荐
提醒：val 为伪标签，指标仅衡量"与洗数据大模型的一致性"，供训练监控与选型；
上线闸门须用人工签认评估集。P/R 的运营点另由 audit/config.json prescreen.threshold
控制，与 C 无关——扫描结论好 ≠ 阈值定好了。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent      # .../xundian-ai/audit/scripts
SCRIPT_ROOT = SCRIPT_DIR.parent                   # .../xundian-ai/audit
REPO = SCRIPT_ROOT.parent                         # .../xundian-ai
sys.path.insert(0, str(SCRIPT_DIR))

import train_prescreen_head as T                 # noqa: E402


def _fmt(c: float) -> str:
    return "%g" % c


def find_cache(explicit: str, cat: str) -> Path | None:
    """特征缓存发现顺序：--features 指定 > 既有正式训头目录（取最新）> 无。"""
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            print(f"[feat] 指定的缓存不存在：{p}", flush=True)
            sys.exit(2)
        return p
    cands = sorted((REPO / "finetune_runs").glob(f"*_{cat}_dinov2/features.npz"))
    return cands[-1] if cands else None


def load_cache(path: Path) -> dict:
    z = np.load(path, allow_pickle=True)
    feats = {str(i): v for i, v in zip(z["image_ids"], z["X"])}
    print(f"[feat] 复用缓存 {len(feats)} 条：{path}", flush=True)
    return feats


def sweep_main() -> int:
    ap = argparse.ArgumentParser(description="模型 B 多 C 扫描（与训头脚本同卷同源）")
    ap.add_argument("--csv", action="append", default=None, help="伪标签 CSV（可多次）；缺省用总账")
    ap.add_argument("--category", default="scene_error", choices=list(T.CATEGORY_PSEUDO))
    ap.add_argument("--Cs", default="0.01,0.1,1,10", help="逗号分隔的正则强度网格")
    ap.add_argument("--out", default=None, help="扫描根目录（默认 finetune_runs/<日期>_<类>_sweep）")
    ap.add_argument("--features", default="", help="features.npz 缓存；缺省自动找正式训头目录")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--resolution", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--sft-test", action="append", default=None,
                    help="锁定测试集 sft_test.json（可多次，缺省 outputs/sft/sft_test.json）；与训头脚本同口径按内容组排除，防 val 混入测试图")
    args = ap.parse_args()

    cs = []
    for tok in str(args.Cs).split(","):
        tok = tok.strip()
        if tok:
            cs.append(float(tok))
    if not cs:
        print("[arg] --Cs 为空", flush=True)
        return 2

    sources = args.csv or [str(T.common.OUTPUTS / "wash_pseudo.csv")]
    rows = T.load_rows(sources)
    smap = T.store_map()
    # 与训头脚本同口径：B 头不得见过锁定测试集（内容组级），否则 val 指标偏乐观。
    rows, exclusion = T.exclude_sft_test(rows, args.sft_test)
    print(f"[data] 来源 {len(sources)} 个 → status=ok 去重 {len(rows)} 行；store 映射 {len(smap)} 条",
          flush=True)

    sweep_dir = Path(args.out) if args.out else REPO / "finetune_runs" / (
        f"{time.strftime('%Y%m%d')}_{args.category}_sweep")
    sweep_dir.mkdir(parents=True, exist_ok=True)

    cache = find_cache(args.features, args.category)
    feats = load_cache(cache) if cache else {}
    if cache is None:
        pcfg = json.loads((SCRIPT_ROOT / "config.json").read_text(encoding="utf-8")).get("prescreen", {})
        model_path = args.model_path or pcfg.get("model_path", "")
        resolution = args.resolution if args.resolution is not None else int(pcfg.get("resolution", 224))
        device = args.device or pcfg.get("device") or "cpu"
        bb = T.Backbone(model_path, resolution, device)
        if not bb.available:
            print(f"[backbone] 不可用且无缓存可复用：{bb.status}", flush=True)
            return 2
        cache = sweep_dir / "features.npz"
        feats = T.extract_features(rows, bb, cache, reuse=True)
    if not feats:
        print("[feat] 特征为空，无法扫描", flush=True)
        return 2

    shared = SimpleNamespace(val_ratio=args.val_ratio, seed=args.seed, threshold=args.threshold)
    per_c, table = {}, []
    for c in cs:
        shared.C = c
        w, b, m = T.train_one(args.category, rows, feats, smap, shared)
        if w is None:
            print(f"[sweep] C={_fmt(c)} 无可用监督，跳过：{m}", flush=True)
            per_c[_fmt(c)] = m
            continue
        cdir = sweep_dir / f"C{_fmt(c)}"
        cdir.mkdir(parents=True, exist_ok=True)
        head_path = cdir / "heads.npz"
        np.savez_compressed(head_path, **{
            f"{args.category}_weight": w,
            f"{args.category}_bias": np.array([b], np.float32)})
        import sklearn
        meta = {
            "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "command": sys.argv + [f"--C={_fmt(c)}"],
            "sources": [str(Path(s).resolve()) for s in sources],
            "categories": [args.category],
            "head_path": str(head_path.resolve()),
            "split": {"val_ratio": args.val_ratio, "seed": args.seed, "group_by": "store_id"},
            "threshold": args.threshold, "C": c,
            "sklearn_version": sklearn.__version__,
            "results": {args.category: m},
            "note": "C 扫描成员；同卷（同缓存/同切分）对比见上级 sweep_summary.json",
        }
        (cdir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
        per_c[_fmt(c)] = m
        table.append((_fmt(c), m))
        print(f"[sweep] C={_fmt(c):>6s} acc={m['accuracy']} P={m['precision']} "
              f"R={m['recall']} F1={m['f1']} confusion={m['confusion']}", flush=True)

    scored = [(m["f1"], c) for c, m in table]
    best = max(scored)[1] if scored else ""
    summary = {
        "swept_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "command": sys.argv,
        "category": args.category,
        "sources": [str(Path(s).resolve()) for s in sources],
        "features_cache": str(Path(cache).resolve()),
        "split": {"val_ratio": args.val_ratio, "seed": args.seed, "group_by": "store_id"},
        "threshold": args.threshold,
        "sft_test_exclusion": exclusion,
        "results_by_C": per_c,
        "best_by_f1": best,
        "note": "指标基于伪标签 val，仅供选型监控；上线闸门须人工签认评估集。"
                "P/R 运营点由 audit/config.json prescreen.threshold 另行校准。",
    }
    (sweep_dir / "sweep_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 72, flush=True)
    print(f"{'C':>8s} | {'acc':>7s} {'P':>7s} {'R':>7s} {'F1':>7s} | heads.npz", flush=True)
    for c, m in table:
        print(f"{c:>8s} | {m['accuracy']:>7} {m['precision']:>7} {m['recall']:>7} "
              f"{m['f1']:>7} | {sweep_dir / ('C' + c) / 'heads.npz'}", flush=True)
    spread = max(m["f1"] for _, m in table) - min(m["f1"] for _, m in table) if table else 0
    if best:
        print(f"推荐（按 val F1）：C={best}", flush=True)
    if table and spread < 0.01:
        print("[结论] 各 C 指标差异 <0.01：性能对正则强度不敏感，用默认 C=1 即可，"
              "别在 C 上继续花时间（P/R 运营点去调 prescreen.threshold）。", flush=True)
    print(f"汇总表：{sweep_dir / 'sweep_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(sweep_main())
