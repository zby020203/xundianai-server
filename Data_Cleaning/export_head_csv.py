#!/usr/bin/env python
"""把 step6 产出的 sharegpt 训练集导出为 CV 预筛头（train_prescreen_head.py）可读的伪标签 CSV。

为什么需要：SFT 训练集里的标签经过了 step6 的加工（空瓶用业务真值复用、负例按比例
下采样、场景 unknown 不监督、拼接图剔除、测试集锁定），这些只存在于 sft_train.json
的答案文本里，原始清洗 CSV 并没有。直接拿清洗 CSV 训头会让 CV 头与 VLM 看到不同的
标签、甚至训到测试图。本脚本从 sft_train.json 反解答案，保证两个模型同一套标签、
同一个训练池（只导训练集，测试集一张不进）。

用法：
    python export_head_csv.py --sft-dir outputs/sft_gpt            # → outputs/sft_gpt/head_train.csv
    python export_head_csv.py --sft-dir outputs/sft_gpt --dry-run   # 只看统计

产物列：status=ok / image_id / stratum / canonical_path / pseudo_scene / pseudo_empty /
pseudo_depth / pseudo_screen / prompt_version / label_source。pseudo_* 取值 1/0/空（空=不监督，与
train_prescreen_head 的 unknown 口径一致；is_screen 无未监督哨兵，拍屏负例=训练集全部 false 行）。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import common                                                # noqa: E402

sys.path.insert(0, str(common.AUDIT))
from audit import vlm                                        # noqa: E402  SCENE_WHITELIST 单一来源


def _answer(sample: dict) -> dict:
    """取 assistant 消息里的答案 JSON（messages 固定 [user, assistant]）。"""
    for m in sample["messages"]:
        if m.get("role") == "assistant":
            return json.loads(m["content"])
    raise ValueError("样本缺少 assistant 消息")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sft-dir", default=str(common.OUTPUTS / "sft_gpt"))
    ap.add_argument("--out", default=None, help="缺省 <sft-dir>/head_train.csv")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    sft_dir = Path(args.sft_dir)
    train = json.loads((sft_dir / "sft_train.json").read_text(encoding="utf-8"))
    test = json.loads((sft_dir / "sft_test.json").read_text(encoding="utf-8"))
    manifest = json.loads((sft_dir / "manifest.json").read_text(encoding="utf-8"))

    # 图片绝对路径 → 清洗行（取 image_id / stratum / canonical_path）
    src_rows = {}
    for src in manifest.get("sources", []):
        for r in common.read_csv(src):
            if r.get("status") == "ok":
                src_rows[str(common.ROOT / r["canonical_path"])] = r
    test_paths = {s["images"][0] for s in test}

    out_rows, missing, in_test = [], 0, 0
    stat = {c: Counter() for c in ("scene", "empty", "depth", "screen")}
    for s in train:
        img = s["images"][0]
        if img in test_paths:
            in_test += 1
            continue
        r = src_rows.get(img)
        if r is None:
            missing += 1
            continue
        a = _answer(s)
        scene = str(a.get("scene", "")).strip()
        # 拍屏正例的 scene 被 step6 置为 screen 枚举但并不监督场景，不能当成场景正例导出
        if a.get("is_screen") is True:
            pseudo_scene = ""
        else:
            pseudo_scene = "" if scene in ("", "unknown") else ("0" if scene in vlm.SCENE_WHITELIST else "1")
        depth = str(a.get("depth", "")).strip()
        pseudo_depth = "" if depth == "unknown" else ("1" if depth == "no" else "0")
        cnt = a.get("empty_bottle_count")            # 约定：-1 = 未监督
        pseudo_empty = "" if cnt is None or int(cnt) < 0 else ("1" if int(cnt) >= 1 else "0")
        # is_screen 无未监督哨兵（未监督行也为 false）：CV 头用全部 false 行当负例，靠 class_weight=balanced 抗不平衡
        pseudo_screen = "1" if a.get("is_screen") is True else "0"
        stat["scene"][pseudo_scene or "unk"] += 1
        stat["depth"][pseudo_depth or "unk"] += 1
        stat["empty"][pseudo_empty or "unk"] += 1
        stat["screen"][pseudo_screen] += 1
        out_rows.append({
            "status": "ok", "image_id": r["image_id"], "stratum": r.get("stratum", ""),
            "canonical_path": r["canonical_path"],
            "pseudo_scene": pseudo_scene, "pseudo_empty": pseudo_empty,
            "pseudo_depth": pseudo_depth, "pseudo_screen": pseudo_screen,
            "prompt_version": manifest.get("prompt_version", ""),
            "label_source": "sft_train.json:" + str(sft_dir.name),
        })

    print(f"[export] 训练集 {len(train)} 张 → 可导出 {len(out_rows)}；在测试集 {in_test}；清洗行缺失 {missing}")
    for c in ("scene", "empty", "depth", "screen"):
        print(f"[export] {c:6s} pos/neg/unk = {stat[c]['1']}/{stat[c]['0']}/{stat[c]['unk']}")
    if args.dry_run:
        return 0
    out = Path(args.out) if args.out else sft_dir / "head_train.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"[export] 写出 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
