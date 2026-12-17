# -*- coding: utf-8 -*-
"""模型 B 训头：冻结 DINOv2 提 CLS 特征 → 每类 sigmoid 逻辑回归头 → 导出 .npz。

架构共识（与 prescreen.py 契约一致）
----------------------------------
- backbone 冻结，只训分类头；加类别只训新头、保留旧头（零遗忘）。
- 头权重 .npz 键名严格镜像 prescreen._load_heads：<category>_weight[dim] + <category>_bias。
- 特征提取口径与推理完全一致：同一个 Backbone(model_path, resolution, device)，
  同一份 preprocess（短边 resize→中心裁→ImageNet 归一化），CLS 在 [:, 0]。

监督口径（与 step6 同源，绝不编造）
----------------------------------
- 只取 pseudo_<类> ∈ {0,1} 的行；unknown("") 一律排除，绝不当负例。
- 按 store_id 分组切 train/val（同店近重复图只进一侧，防泄漏）；store_id 缺失退化为
  按 image_id 独立分组。master_labels.csv 提供 image_id→store_id。
- 类权重平衡（class_weight="balanced"）应对正例少数类；阈值默认 0.5（召回优先）。
- 公平性闸门：默认按内容组（md5 相同 ∪ dHash 汉明<=6，与 step6 切分同源）排除
  锁定测试集 sft_test.json 的行——B 头若训过测试图，e2e 级联臂的预筛分数偏熟、
  指标系统性偏乐观。--no-exclude-sft-test 仅用于复现旧口径。

产物（每次训练一个独立目录，日期+功能命名）
------------------------------------------
    finetune_runs/<YYYYMMDD>_<类别>_dinov2/
        heads.npz      ← 分类头（config.prescreen.head_path 指向它即生效）
        features.npz   ← 特征缓存（--reuse-features 复用，免重复提特征）
        meta.json      ← 命令/来源/样本/切分/指标/backbone 口径/版本

用法
----
    python audit/scripts/train_prescreen_head.py \
        --csv Data_Cleaning/outputs/runs/<目录>/increment.csv --category scene_error
    # 加新类（旧头自动保留）：
    python audit/scripts/train_prescreen_head.py --category depth_insufficient --reuse-features
    # 排除测试集重训（--features 指向旧缓存可免重提特征，且不会覆写来源缓存）：
    python audit/scripts/train_prescreen_head.py --csv <wash.csv> --category scene_error \
        --features finetune_runs/20261209_scene_error_dinov2/features.npz \
        --out finetune_runs/20261211_scene_error_dinov2 --threshold 0.3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

SCRIPT_ROOT = Path(__file__).resolve().parent.parent      # .../xundian-ai/audit
REPO = SCRIPT_ROOT.parent                                  # .../xundian-ai
DC = REPO / "Data_Cleaning"
sys.path.insert(0, str(DC))
sys.path.insert(0, str(SCRIPT_ROOT))

import common                                              # noqa: E402
from audit.backbone import Backbone                        # noqa: E402

# 类别 token → wash CSV 三态列（与 prescreen.categories 命名一致）。
CATEGORY_PSEUDO = {
    "scene_error": "pseudo_scene",
    "depth_insufficient": "pseudo_depth",
    "empty_bottle": "pseudo_empty",
    "screen": "pseudo_screen",
}


def _tri(x) -> int | None:
    s = str(x if x is not None else "").strip()
    return 1 if s == "1" else (0 if s == "0" else None)


def load_rows(sources: list) -> list:
    """读来源 CSV：只收 status=ok，同 image_id 保留最后一条（compare_wash 口径）。"""
    by_id = {}
    for src in sources:
        p = Path(src)
        if not p.is_file():
            print(f"[data] 来源不存在，跳过：{src}", flush=True)
            continue
        for r in common.read_csv(p):
            if r.get("image_id") and str(r.get("status", "")).strip().lower() == "ok":
                by_id[r["image_id"]] = r
    return list(by_id.values())


def store_map() -> dict:
    """image_id → store_id（按店分组切分用）。"""
    if not common.MASTER_PATH.is_file():
        return {}
    return {r["image_id"]: (r.get("store_id") or "").strip()
            for r in common.read_master() if r.get("image_id")}


# 与 step6_build_sft.py 同源：dHash 汉明距离 <= 6 视为同内容近重复。
NEAR_DUP_HAMMING = 6


def _fingerprint(path: Path):
    """md5（字节级同图）+ dHash 64bit（近重复），算法与 step6 同源。"""
    import hashlib
    from PIL import Image
    md5 = hashlib.md5(path.read_bytes()).hexdigest()
    a = np.asarray(Image.open(path).convert("L").resize((9, 8)), dtype=np.int16)
    return md5, np.packbits((a[:, 1:] > a[:, :-1]).flatten())


def exclude_sft_test(rows: list, test_paths: list | None = None) -> tuple:
    """内容组级排除锁定测试集：md5 相同 ∪ dHash 汉明<=NEAR_DUP_HAMMING 的行一律剔除。

    为什么必须排除：B 头若训过测试图（同字节副本/近重复），e2e 级联臂的预筛分数
    偏熟，级联指标系统性偏乐观。排除口径与 step6 内容组切分同源，按内容而非 ID
    比对，杜绝“按 ID 排除漏掉近重复副本”。图缺失/打不开的行不比较、原样保留
    （后续提特征阶段自然剔除）。返回 (保留行, 统计)。
    """
    import json as _json
    test_paths = [Path(p) for p in (test_paths or [common.OUTPUTS / "sft" / "sft_test.json"])]
    test_fps = []
    for test_path in test_paths:
        if not test_path.is_file():
            print(f"[exclude] 未找到锁定测试集 {test_path}，跳过", flush=True)
            continue
        for s in _json.loads(test_path.read_text(encoding="utf-8")):
            try:
                test_fps.append(_fingerprint(Path(s["images"][0])))
            except Exception:
                continue
    if not test_fps:
        return rows, {"skipped": "sft_test.json not found"}
    test_md5 = {m for m, _ in test_fps}
    test_hash = np.stack([h for _, h in test_fps]) if test_fps else None
    table = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    kept, by_md5, by_dhash = [], 0, 0
    for r in rows:
        cp = str(r.get("canonical_path", "")).strip()
        img = common.ROOT / cp.replace("/", os.sep) if cp else None
        if img is None or not img.is_file():
            kept.append(r)
            continue
        try:
            md5, h = _fingerprint(img)
        except Exception:
            kept.append(r)
            continue
        if md5 in test_md5:
            by_md5 += 1
            continue
        if test_hash is not None:
            dist = table[h[None, :] ^ test_hash].sum(axis=-1)
            if int(dist.min()) <= NEAR_DUP_HAMMING:
                by_dhash += 1
                continue
        kept.append(r)
    stats = {"test_size": len(test_fps), "excluded_md5": by_md5,
             "excluded_dhash": by_dhash, "excluded_total": by_md5 + by_dhash,
             "near_dup_hamming": NEAR_DUP_HAMMING, "sft_test": [str(p) for p in test_paths]}
    print(f"[exclude] 锁定测试集 {len(test_fps)} 张：剔除 md5 同图 {by_md5} 行 + "
          f"近重复 {by_dhash} 行（dHash<={NEAR_DUP_HAMMING}）", flush=True)
    return kept, stats


def group_split(groups: list, val_ratio: float, seed: int) -> tuple:
    """按组（store）切分：整组进 train 或 val，杜绝同店跨侧泄漏。"""
    uniq = sorted(set(groups))
    rng = np.random.RandomState(seed)
    rng.shuffle(uniq)
    n_val = max(1, int(round(len(uniq) * val_ratio))) if len(uniq) > 1 else 0
    val_groups = set(uniq[:n_val])
    is_val = np.array([g in val_groups for g in groups])
    return ~is_val, is_val


def extract_features(rows: list, bb: Backbone, cache_path: Path, reuse: bool,
                     write_path: Path | None = None) -> dict:
    """逐图提 CLS 特征，返回 image_id→vec。可复用缓存。

    cache_path 是读取来源；写回落 write_path（缺省=cache_path）。分离读写是为了
    跨目录复用旧缓存而不覆写它：复用 20261209 的缓存训新头时，若写回仍落旧路径，
    会把旧缓存覆写成“排除后子集”，破坏既有训练血统的可复现性。
    """
    import cv2
    cache = {}
    if reuse and cache_path.is_file():
        z = np.load(cache_path, allow_pickle=True)
        cache = {str(i): v for i, v in zip(z["image_ids"], z["X"])}
        print(f"[feat] 复用缓存 {len(cache)} 条：{cache_path}", flush=True)
    feats, miss, done = {}, 0, 0
    for r in rows:
        iid = r["image_id"]
        if iid in cache:
            feats[iid] = cache[iid]
            continue
        cp = str(r.get("canonical_path", "")).strip()
        img = common.ROOT / cp.replace("/", os.sep) if cp else None
        if img is None or not img.is_file():
            miss += 1
            continue
        bgr = cv2.imread(str(img), cv2.IMREAD_COLOR)
        if bgr is None:
            miss += 1
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        vec, st = bb.extract(rgb)
        if st != "ok":
            miss += 1
            continue
        feats[iid] = vec.astype(np.float32)
        done += 1
        if done % 200 == 0:
            print(f"[feat] 已提 {done} 张（缺失/失败 {miss}）", flush=True)
    print(f"[feat] 本次新提 {done} 张，可用 {len(feats)}，缺失/失败 {miss}", flush=True)
    if feats:
        ids = list(feats.keys())
        np.savez_compressed(write_path or cache_path, image_ids=np.array(ids),
                            X=np.stack([feats[i] for i in ids]))
    return feats


def train_one(cat: str, rows: list, feats: dict, smap: dict, args) -> tuple:
    """训一个类头，返回 (weight, bias, meta)。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                                 precision_score, recall_score)
    col = CATEGORY_PSEUDO[cat]
    ids, ys, gs = [], [], []
    for r in rows:
        y = _tri(r.get(col))
        iid = r["image_id"]
        if y is None or iid not in feats:
            continue
        ids.append(iid)
        ys.append(y)
        gs.append(smap.get(iid) or iid)   # store 缺失退化为独立组
    if not ids:
        return None, None, {"error": "no_supervision"}
    X = np.stack([feats[i] for i in ids])
    y = np.array(ys)
    tr, va = group_split(gs, args.val_ratio, args.seed)
    if tr.sum() == 0 or va.sum() == 0:   # 兜底：组太少时按样本随机切
        rng = np.random.RandomState(args.seed)
        perm = rng.permutation(len(y))
        n_val = max(1, int(len(y) * args.val_ratio))
        va = np.zeros(len(y), bool)
        va[perm[:n_val]] = True
        tr = ~va
    clf = LogisticRegression(class_weight="balanced", max_iter=2000, C=args.C)
    clf.fit(X[tr], y[tr])
    prob = clf.predict_proba(X[va])[:, 1]
    pred = (prob >= args.threshold).astype(int)
    yv = y[va]
    metrics = {
        "n_train": int(tr.sum()), "n_val": int(va.sum()),
        "n_pos": int(y.sum()), "n_neg": int((y == 0).sum()),
        "n_stores_train": len(set(np.array(gs)[tr])),
        "n_stores_val": len(set(np.array(gs)[va])),
        "val_pos": int(yv.sum()), "val_neg": int((yv == 0).sum()),
        "accuracy": round(float(accuracy_score(yv, pred)), 4),
        "precision": round(float(precision_score(yv, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(yv, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(yv, pred, zero_division=0)), 4),
        "confusion": confusion_matrix(yv, pred, labels=[0, 1]).tolist(),
        "threshold": args.threshold,
    }
    w = clf.coef_[0].astype(np.float32)
    b = float(clf.intercept_[0])
    return w, b, metrics


def main() -> int:
    ap = argparse.ArgumentParser(description="模型 B 训头（冻结 DINOv2 + sigmoid 逻辑回归）")
    ap.add_argument("--csv", action="append", default=None, help="伪标签 CSV（可多次）；缺省用总账")
    ap.add_argument("--category", nargs="+", default=["scene_error"],
                    choices=list(CATEGORY_PSEUDO), help="要训的类（旧头自动保留）")
    ap.add_argument("--out", default=None, help="输出目录（默认 finetune_runs/<日期>_<类>_dinov2）")
    ap.add_argument("--model-path", default=None, help="DINOv2 权重目录（缺省读 config.prescreen）")
    ap.add_argument("--resolution", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--C", type=float, default=1.0, help="逻辑回归正则强度倒数")
    ap.add_argument("--reuse-features", action="store_true", help="复用 out/features.npz 缓存")
    ap.add_argument("--features", default=None,
                    help="特征缓存读取路径（缺省 <out>/features.npz）；显式指定即视为复用，"
                         "写回始终落 <out>/features.npz（不覆写来源缓存）")
    ap.add_argument("--sft-test", action="append", default=None,
                    help="锁定测试集 sft_test.json 路径（可多次，缺省 outputs/sft/sft_test.json）；"
                         "训练头前按内容组排除其全部图片")
    ap.add_argument("--no-exclude-sft-test", action="store_true",
                    help="关闭锁定测试集内容组排除（仅复现旧口径用；默认排除，防预筛头见过测试图）")
    ap.add_argument("--dry-run", action="store_true", help="只统计标签/店分布，不提特征不训练")
    args = ap.parse_args()

    pcfg = json.loads((SCRIPT_ROOT / "config.json").read_text(encoding="utf-8")).get("prescreen", {})
    model_path = args.model_path or pcfg.get("model_path", "")
    resolution = args.resolution if args.resolution is not None else int(pcfg.get("resolution", 224))
    device = args.device or pcfg.get("device", "cpu")

    sources = args.csv or [str(common.OUTPUTS / "wash_pseudo.csv")]
    rows = load_rows(sources)
    smap = store_map()
    # 公平性闸门：B 头不得训过锁定测试集（内容组级），否则 e2e 级联臂预筛指标偏乐观。
    exclusion = {}
    if not args.no_exclude_sft_test:
        rows, exclusion = exclude_sft_test(rows, args.sft_test)
    print(f"[data] 来源 {len(sources)} 个 → status=ok 去重 {len(rows)} 行；store 映射 {len(smap)} 条",
          flush=True)

    if args.dry_run:
        for cat in args.category:
            col = CATEGORY_PSEUDO[cat]
            c = Counter(_tri(r.get(col)) for r in rows)
            print(f"[dry] {cat}: pos={c[1]} neg={c[0]} unknown/排除={c[None]}", flush=True)
        print("[DRY-RUN] 不提特征、不训练。", flush=True)
        return 0

    date = time.strftime("%Y%m%d")
    cat_tag = "_".join(args.category)
    out_dir = Path(args.out) if args.out else REPO / "finetune_runs" / f"{date}_{cat_tag}_dinov2"
    out_dir.mkdir(parents=True, exist_ok=True)

    bb = Backbone(model_path, resolution, device)
    if not bb.available:
        print(f"[backbone] 不可用，无法训头：{bb.status}", flush=True)
        return 2
    cache_read = Path(args.features) if args.features else out_dir / "features.npz"
    # 显式给 --features 即视为复用（否则用户容易漏配 --reuse-features 白提一遍特征）。
    feats = extract_features(rows, bb, cache_read,
                            args.reuse_features or bool(args.features),
                            write_path=out_dir / "features.npz")

    # 零遗忘：载入已有头，保留未重训的旧类。
    head_path = out_dir / "heads.npz"
    heads = {}
    if head_path.is_file():
        z = np.load(head_path)
        heads = {k: z[k] for k in z.files}
    results = {}
    for cat in args.category:
        w, b, m = train_one(cat, rows, feats, smap, args)
        if w is None:
            print(f"[train] {cat} 无可用监督，跳过：{m}", flush=True)
            results[cat] = m
            continue
        heads[f"{cat}_weight"] = w
        heads[f"{cat}_bias"] = np.array([b], np.float32)
        results[cat] = m
        print(f"[train] {cat}: train={m['n_train']} val={m['n_val']} "
              f"pos/neg={m['n_pos']}/{m['n_neg']} | val acc={m['accuracy']} "
              f"P={m['precision']} R={m['recall']} F1={m['f1']} "
              f"confusion={m['confusion']}", flush=True)
    if not any(f"{c}_weight" in heads for c in args.category):
        print("[train] 本次无任何头训成，不写 heads.npz", flush=True)
        return 2
    np.savez_compressed(head_path, **heads)

    import sklearn
    meta = {
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "command": sys.argv,
        "sources": [str(Path(s).resolve()) for s in sources],
        "categories": args.category,
        "head_path": str(head_path.resolve()),
        "backbone": {"model_path": model_path, "resolution": resolution,
                     "device": device, "dim": bb.dim},
        "split": {"val_ratio": args.val_ratio, "seed": args.seed, "group_by": "store_id"},
        "threshold": args.threshold, "C": args.C,
        "sft_test_exclusion": exclusion,
        "sklearn_version": sklearn.__version__,
        "results": results,
        "heads_in_file": sorted(k for k in heads if k.endswith("_weight")),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    # 产物边界：微调台账只写本目录 meta.json，不跨写 Data_Cleaning/run_summary.json
    # （数据区只管数据生产线；共识：Data_Cleaning 管数据，finetune_runs 管模型）。
    print("=" * 60, flush=True)
    print(f"头权重   : {head_path}", flush=True)
    print(f"特征缓存 : {out_dir / 'features.npz'}", flush=True)
    print(f"训练说明 : {out_dir / 'meta.json'}", flush=True)
    print(f"生效方式 : 把 audit/config.json 的 prescreen.head_path 设为 {head_path}", flush=True)
    print("提醒：val 指标基于伪标签，仅供训练监控；上线闸门须用人工签认评估集。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())