# -*- coding: utf-8 -*-
"""洗数据 A/B 对比：同一批图、两版提示词口径的伪标签逐行对照。

用途
----
改 WASH_PROMPT 后重洗同一批图（seed 不变 → image_id 集合不变），本脚本把新旧两版
CSV 按 image_id join，输出：
- 每类三态转移矩阵（pos/neg/unknown 各自流向）；
- 翻转清单（含两版 evidence 原文 + canonical 图路径），供人工逐张裁决。

**重要**：对比只能证明"标签变了"，不能证明"新口径更准"。没有人工真值锚点时，
翻转方向的正确性必须由人看图裁决——本脚本的作用是把需要看的图缩到最小集合。

用法
----
    python compare_wash.py                                   # 默认 v2 基线 vs 当前主表，聚焦 depth
    python compare_wash.py --focus all
    python compare_wash.py --old outputs/wash_archive/wash_pseudo_wash_v2.csv --new outputs/wash_pseudo.csv
    python compare_wash.py --focus depth --limit 30

口径版本升级时 step5 会自动把旧行归档成 wash_archive/wash_pseudo_<旧版本>.csv（原始响应
JSONL 同版本成对归档），那就是 --old 的默认值。多版基线共存时用 --old 显式指定。
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import common

# focus 名 -> (三态伪标签列, 模型直出标签列)
CLASSES = {
    "depth": ("pseudo_depth", "depth_insufficient"),
    "scene": ("pseudo_scene", "scene_error"),
    "empty": ("pseudo_empty", "empty_bottle"),
    "screen": ("pseudo_screen", "is_screen"),
}
STATES = ("pos", "neg", "unknown")


def tri(v) -> str:
    s = str(v).strip()
    if s == "1":
        return "pos"
    if s == "0":
        return "neg"
    return "unknown"


def default_old_path() -> Path:
    """基线默认取归档区的 v2；兼容归档机制上线前平铺在 outputs 根的旧文件。"""
    p = common.WASH_ARCHIVE / "wash_pseudo_wash_v2.csv"
    if p.exists():
        return p
    legacy = common.OUTPUTS / "wash_pseudo_wash_v2.csv"
    return legacy if legacy.exists() else p


def load_ok(path: Path) -> dict:
    """只取 status=ok 的行；同 image_id 多行时保留最后一条（最新一次成功）。"""
    if not path.exists():
        arch = common.WASH_ARCHIVE
        avail = sorted(p.name for p in arch.glob("wash_pseudo_*.csv")) if arch.exists() else []
        hint = (f"\n[compare] 归档区现有基线：{', '.join(avail)}（用 --old 指定其中一个）"
                if avail else
                "\n[compare] 归档区还没有基线：先跑一次口径升级后的 step5，旧结果会自动归档")
        raise SystemExit(f"[compare] 找不到文件：{path}{hint}")
    out = {}
    skipped = 0
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if not r.get("image_id"):
                continue
            if str(r.get("status", "")).strip().lower() != "ok":
                skipped += 1
                continue
            out[r["image_id"]] = r
    if skipped:
        print(f"[compare] {path.name}: 剔除非 ok 行 {skipped} 条")
    return out


def flip_kind(a: str, b: str) -> str:
    if a == b:
        return "same"
    return f"{a}->{b}"


def main() -> int:
    ap = argparse.ArgumentParser(description="洗数据两版口径 A/B 对比")
    ap.add_argument("--old", default=None,
                    help="基线 CSV（默认 outputs/wash_archive/wash_pseudo_wash_v2.csv）")
    ap.add_argument("--new", default=None, help="新版 CSV（默认 outputs/wash_pseudo.csv）")
    ap.add_argument("--focus", default="depth", choices=list(CLASSES) + ["all"],
                    help="打印翻转明细的类别；all=四类都打")
    ap.add_argument("--limit", type=int, default=20, help="每类最多打印几条翻转明细")
    ap.add_argument("--out", default=None, help="对比结果 CSV 输出路径")
    args = ap.parse_args()

    old_path = Path(args.old) if args.old else default_old_path()
    new_path = Path(args.new) if args.new else common.OUTPUTS / "wash_pseudo.csv"
    old, new = load_ok(old_path), load_ok(new_path)
    ids = sorted(set(old) & set(new))
    only_old, only_new = sorted(set(old) - set(new)), sorted(set(new) - set(old))

    print("=" * 72)
    print(f"基线: {old_path.name}  ({len(old)} 张 ok, 口径 {sorted({r.get('prompt_version') for r in old.values()})})")
    print(f"新版: {new_path.name}  ({len(new)} 张 ok, 口径 {sorted({r.get('prompt_version') for r in new.values()})})")
    print(f"可对比交集: {len(ids)} 张 | 仅基线有: {len(only_old)} | 仅新版有: {len(only_new)}")
    if not ids:
        print("[compare] 交集为空，无法对比。确认两版是同一 seed 抽的同一批图。")
        return 1

    focus = list(CLASSES) if args.focus == "all" else [args.focus]
    rows_out = []
    for cls in CLASSES:
        pcol, rcol = CLASSES[cls]
        mat = Counter()
        flips = []
        for iid in ids:
            a, b = old[iid], new[iid]
            ta, tb = tri(a.get(pcol)), tri(b.get(pcol))
            mat[(ta, tb)] += 1
            if ta != tb:
                flips.append((iid, ta, tb, a, b))
        dist_a = Counter(tri(old[i].get(pcol)) for i in ids)
        dist_b = Counter(tri(new[i].get(pcol)) for i in ids)
        print("\n" + "-" * 72)
        print(f"[{cls}] 分布  基线 {dict(dist_a)}  →  新版 {dict(dist_b)}")
        print(f"[{cls}] 三态转移矩阵（行=基线, 列=新版）")
        print(f"  {'':9s}" + "".join(f"{s:>9s}" for s in STATES))
        for a in STATES:
            print(f"  {a:9s}" + "".join(f"{mat[(a, b)]:9d}" for b in STATES))
        n_flip = len(flips)
        agree = len(ids) - n_flip
        print(f"[{cls}] 一致 {agree}/{len(ids)} ({agree/len(ids)*100:.1f}%)，翻转 {n_flip} 张")
        if cls in focus and flips:
            print(f"[{cls}] 翻转明细（人工裁决就看这些，图路径可直接打开）：")
            for iid, ta, tb, a, b in flips[:args.limit]:
                cp = b.get("canonical_path") or a.get("canonical_path") or ""
                print(f"\n  {iid}  [{b.get('stratum')}]  {ta} -> {tb}"
                      f"  (conf {a.get('confidence')} -> {b.get('confidence')})")
                print(f"    图: {common.ROOT / cp.replace('/', chr(92))}")
                print(f"    基线直出={a.get(rcol)!r}  证据: {a.get('evidence', '')[:88]}")
                print(f"    新版直出={b.get(rcol)!r}  证据: {b.get('evidence', '')[:88]}")
            if n_flip > args.limit:
                print(f"\n  ...另有 {n_flip - args.limit} 张，见输出 CSV")
        for iid, ta, tb, a, b in flips:
            rows_out.append({
                "image_id": iid, "class": cls, "flip": flip_kind(ta, tb),
                "stratum": b.get("stratum", ""), "canonical_path": b.get("canonical_path", ""),
                "old_state": ta, "new_state": tb,
                "old_raw": a.get(rcol, ""), "new_raw": b.get(rcol, ""),
                "old_conf": a.get("confidence", ""), "new_conf": b.get("confidence", ""),
                "old_evidence": a.get("evidence", ""), "new_evidence": b.get("evidence", ""),
                "old_scene": a.get("scene", ""), "new_scene": b.get("scene", ""),
                "human_verdict": "", "human_note": "",
            })

    out_path = Path(args.out) if args.out else common.OUTPUTS / "wash_compare.csv"
    cols = ["image_id", "class", "flip", "stratum", "canonical_path",
            "old_state", "new_state", "old_raw", "new_raw", "old_conf", "new_conf",
            "old_evidence", "new_evidence", "old_scene", "new_scene",
            "human_verdict", "human_note"]
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows_out)
    print("\n" + "=" * 72)
    print(f"翻转清单已落：{out_path}（{len(rows_out)} 行，含 human_verdict/human_note 空列供你填裁决）")
    print("提醒：翻转≠更准。请逐张看图填 human_verdict（对/错/存疑），再决定是否采用新口径。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
