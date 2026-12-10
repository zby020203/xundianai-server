# -*- coding: utf-8 -*-
"""切分泄露审计 v2（只读不写产物）。

通道与口径（v1 修正：image_id 是内容哈希命名但非像素哈希；CSV 带 BOM 须 common.read_csv）：
1. 同图跨侧：路径/stem 交集（必须 0）
2. 路由错配：manifest 名单(hash) 经 csv 映射到 stem 后与 test 成员比对（必须一致）
3. 同内容跨侧：全量 md5，test 图在 train 有字节级孪生的张数/比例（直接泄露，致命）
4. 近重复跨侧：dHash 汉明 <=6 且 md5 不同（连拍/重编码，强泄露）
5. 同店跨侧：master store_id（hash 键）重叠店中 test 图比例（弱泄露，布局记忆）
6. md5 孪生组内标签一致性（scene 真值是否冲突 → 数据质量旁证）
val 结构性结论另见 llamafactory data_utils.py：train_test_split 只切 train 池。

用法：python check_split_leakage.py
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

import common

SFT = common.OUTPUTS / "sft"


def dhash_bytes(path: str) -> np.ndarray:
    im = Image.open(path).convert("L").resize((9, 8))
    a = np.asarray(im, dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).flatten())


def md5(path: str) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def main() -> int:
    train = json.load(open(SFT / "sft_train.json", encoding="utf-8"))
    test = json.load(open(SFT / "sft_test.json", encoding="utf-8"))
    man = json.load(open(SFT / "manifest.json", encoding="utf-8"))
    ptr = [s["images"][0] for s in train]
    pte = [s["images"][0] for s in test]
    str_ = [Path(p).stem for p in ptr]
    ste = [Path(p).stem for p in pte]
    print("=" * 64)
    print(f"[1] 同图跨侧: 路径交集 {len(set(ptr) & set(pte))} / stem 交集 {len(set(str_) & set(ste))}（必须 0）")

    rows = common.read_csv(Path(man["sources"][0]))
    h2s = {r["image_id"]: Path(r["canonical_path"]).stem for r in rows if r.get("canonical_path")}
    s2h = {v: k for k, v in h2s.items()}
    locked_stems = {h2s.get(i) for i in man["split"]["test_ids"]}
    print(f"[2] 路由: 名单映射后==test成员 {locked_stems == set(ste)}；名单落 train {len(locked_stems & set(str_))}（必须 0）")

    print("[3] 全量 md5 跨侧孪生（字节级同图异名）...")
    mtr = {p: md5(p) for p in ptr}
    mte = {p: md5(p) for p in pte}
    train_by_md5 = defaultdict(list)
    for p, h in mtr.items():
        train_by_md5[h].append(p)
    twin_te = [p for p, h in mte.items() if h in train_by_md5]
    print(f"    test 有 train 字节孪生: {len(twin_te)}/{len(pte)} = {len(twin_te) / len(pte):.1%}  ← 直接泄露面")
    print(f"    train 侧涉及张数: {sum(len(train_by_md5[mte[p]]) for p in twin_te)}")
    # 孪生组标签一致性
    scene_tr = {Path(s['images'][0]).stem: json.loads(s['messages'][1]['content']).get('scene') for s in train}
    scene_te = {Path(s['images'][0]).stem: json.loads(s['messages'][1]['content']).get('scene') for s in test}
    disagree = 0
    for p in twin_te:
        for q in train_by_md5[mte[p]]:
            if scene_tr[Path(q).stem] != scene_te[Path(p).stem]:
                disagree += 1
    print(f"[6] 孪生组 scene 标签冲突对数: {disagree}（0=同图同标，数据自洽）")

    print("[4] dHash 近重复（md5 不同）...")
    htr = np.stack([dhash_bytes(p) for p in ptr])
    hte = np.stack([dhash_bytes(p) for p in pte])
    table = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    dist = table[htr[:, None, :] ^ hte[None, :, :]].sum(axis=-1)
    same_md5 = np.array([[mtr[a] == mte[b] for b in pte] for a in ptr])
    for th in (4, 6):
        mask = (dist <= th) & ~same_md5
        n_te = int(mask.any(axis=0).sum())
        print(f"    dist<={th} 且 md5 不同: {int(mask.sum())} 对，涉及 test {n_te} 张")
    print(f"    合计受泄露影响 test（md5 孪生 ∪ dist<=6）: "
          f"{len(set(twin_te) | {pte[j] for j in np.where((dist <= 6).any(axis=0))[0]})}/{len(pte)}")

    master = {r["image_id"]: (r.get("store_id") or "").strip() for r in common.read_master()}
    store_of = lambda stem: master.get(s2h.get(stem, ""), "") or stem.split("_")[0]
    st_tr, st_te = {store_of(s) for s in str_}, {store_of(s) for s in ste}
    both = st_tr & st_te
    n_both = sum(1 for s in ste if store_of(s) in both)
    print(f"[5] 同店跨侧: 店 train {len(st_tr)} / test {len(st_te)} / 重叠 {len(both)}；"
          f"test 落重叠店 {n_both}/{len(ste)} = {n_both / len(ste):.1%}（弱泄露）")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())