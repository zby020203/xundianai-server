# -*- coding: utf-8 -*-
"""Data_Cleaning ⑥SFT 数据构建：伪标签 CSV → LLaMA-Factory sharegpt 多模态训练集。

定位
----
- 接在 step5 之后，是模型 A（VLM）逐问题微调的数据生产线出口。
- 消费 wash CSV（总账或 runs/<目录>/increment.csv），产出 sharegpt 格式 JSON，
  可直接注册进 llama-factory/data/dataset_info.json（本脚本同时生成注册片段）。
- 这是训练伪标签，不是评估真值；评估集仍须人工签认，严禁拿本输出自评（循环评估）。

两条固化进代码的纪律（不靠人记得）
----------------------------------
1. 累积回放（防遗忘）：--categories 传的是**全部已交付类别**，不是本轮新类。
   脚本每次都从所有来源 CSV 重建覆盖全部已交付类别的完整数据集；
   输出目录已有 manifest.json 时，自动并入历史已交付类别与来源（--fresh 可重置）。
   训练侧配套纪律：每轮从**原始基座**重新 QLoRA，不要在上一轮 merge 产物上续训。
2. 问卷同源（防训练/推理不一致）：user 消息文本 import audit.vlm.PROMPT，
   与识别链路是同一份 prompt_vlm.json（含 prompt_version）。问卷改版后重跑本脚本，
   全部样本自动按新问卷重建，不存在新旧问卷混卷。manifest 记录问卷版本与 md5 供验收核对。
3. 训练/测试切分（防测试集污染，v2 内容组级）：源数据存在同一照片复用挂多店
   （同像素异名），按 image_id 切分会让孪生副本跨侧造成直接泄露（实测 74% test 受染）。
   故切分前先聚内容组：md5 相同 ∪ dHash 汉明<=6 为一组，整组进 train 或 test；
   组内 scene 标签冲突（同像素不同真值）整组剔除；每组仅留一个代表样本避免复用照片过度加权。
   首次按代表样本的监督极性分层抽 --test-ratio，测试集代表 image_id 锁进 manifest；
   此后重建按名单分流（新内容组只进训练）；旧版 v1 名单（无 content_grouped 标记）自动作废重抽。
   评估用 eval_sft.py 跑 sft_test.json，严禁把 xundian_sft_test 注册进训练。

监督信号口径（三态 → 问卷字段，绝不编造）
----------------------------------------
- 只监督已交付类别中三态为 pos/neg 的字段；unknown 与未交付类别一律填中性值
  （scene/depth=unknown、empty_bottle_count=-1、is_screen=false），不当负例。
- depth：pseudo_depth pos→no（纵深不足）/ neg→yes；empty：pos→1（wash 无计数，
  保守取"至少 1 支"）/ neg→0；screen：pos→true / neg→false。
- scene：pos 取 wash 的非白名单枚举（缺失/矛盾时退 other）；neg 只采信白名单枚举，
  枚举缺失或与标签矛盾时该样本 scene 不监督（填 unknown）。
- around/behind/empty_obs：wash_v3 是标签直出、无逐字段观察，统一填 unknown，
  不编造观察文本；reason 用 wash 的 evidence 原文（强模型真实观察依据）。
- 样本入选条件：至少一个已交付类别拿到 pos/neg 监督；否则整行排除。

用法
----
    # 第一期：只交付场景错误（先空跑看统计）
    python step6_build_sft.py --categories scene --csv outputs/runs/<目录>/increment.csv --dry-run
    python step6_build_sft.py --categories scene --csv outputs/runs/<目录>/increment.csv
    # 第二期：加纵深——manifest 自动并入旧类 scene，无需重复传（传了也只取并集）
    python step6_build_sft.py --categories depth
    # 产物：outputs/sft/sft_sharegpt.json（全量）+ sft_train.json + sft_test.json
    #       + dataset_info_snippet.json + manifest.json（含测试集锁定名单）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

import common

# 正常 import audit 包（与 step5 同法）：问卷 PROMPT/版本号与识别链路单一来源。
sys.path.insert(0, str(common.AUDIT))
from audit import vlm                                 # noqa: E402
from audit.logutil import get_logger, setup_logging   # noqa: E402

log = get_logger("sft")

# 类别 token 与 audit 判定标签的对照（打印统计用；监督字段映射见 build_answer）。
CATEGORIES = ("scene", "depth", "empty", "screen")
CAT_LABEL = {"scene": "场景错误", "depth": "纵深不足", "empty": "空瓶", "screen": "套拍-相似图"}

# 已知场景枚举集（与 step5/audit.vlm 同源）。
_SCENE_KNOWN = vlm.SCENE_WHITELIST | {
    "snack_shelf", "other_shelf", "counter", "table", "outdoor", "storage", "screen", "other"}

SFT_DIR = common.OUTPUTS / "sft"
DATASET_NAME = "sft_sharegpt.json"
MANIFEST_NAME = "manifest.json"
SNIPPET_NAME = "dataset_info_snippet.json"
DATASET_KEY = "xundian_sft"
TEST_DATASET_KEY = "xundian_sft_test"


def _tri(x) -> int | None:
    """三态解析：'1'→1(pos) / '0'→0(neg) / 其余→None(unknown，不监督)。"""
    s = str(x if x is not None else "").strip()
    return 1 if s == "1" else (0 if s == "0" else None)


def _scene_field(row: dict, tri: int | None, delivered: set) -> tuple:
    """scene 字段：返回 (枚举值, 是否形成监督)。矛盾/缺失宁可不监督，绝不编造。"""
    if "scene" not in delivered or tri is None:
        return "unknown", False
    enum = str(row.get("scene", "")).strip().lower()
    known = enum in _SCENE_KNOWN
    if tri == 1:  # 场景错误实锤：必须非白名单
        if known and enum not in vlm.SCENE_WHITELIST:
            return enum, True
        return "other", True  # 错误实锤但枚举缺失/矛盾 → 保守归 other（仍非白名单）
    # 合格：只采信白名单枚举；枚举缺失或矛盾 → 不监督（填 unknown 教不出东西）
    if known and enum in vlm.SCENE_WHITELIST:
        return enum, True
    return "unknown", False


def build_answer(row: dict, delivered: set) -> tuple:
    """一行伪标签 → (问卷格式答案 dict, 该类监督明细)。无任何监督时返回 (None, {})。"""
    tris = {c: _tri(row.get("pseudo_" + c)) for c in CATEGORIES}
    supervised = {}

    scene, ok = _scene_field(row, tris["scene"], delivered)
    if ok:
        supervised["scene"] = "pos" if tris["scene"] == 1 else "neg"

    # 拍屏实锤时画面位置无意义（与 derive_tri_state 一致）：scene 归 screen 枚举。
    is_screen = False
    if "screen" in delivered and tris["screen"] is not None:
        is_screen = tris["screen"] == 1
        supervised["screen"] = "pos" if is_screen else "neg"
        if is_screen:
            enum = str(row.get("scene", "")).strip().lower()
            scene = enum if enum in _SCENE_KNOWN else "screen"

    depth = "unknown"
    if "depth" in delivered and tris["depth"] is not None:
        depth = "no" if tris["depth"] == 1 else "yes"
        supervised["depth"] = "pos" if tris["depth"] == 1 else "neg"

    count = -1
    if "empty" in delivered and tris["empty"] is not None:
        count = 1 if tris["empty"] == 1 else 0  # wash 无计数，pos 保守取"至少 1 支"
        supervised["empty"] = "pos" if tris["empty"] == 1 else "neg"

    if not supervised:
        return None, {}

    try:
        conf = float(row.get("confidence", ""))
        if not 0 < conf <= 1:
            conf = 0.8
    except (TypeError, ValueError):
        conf = 0.8

    # 字段顺序与问卷一致；观察字段无监督来源，统一 unknown（不编造）。
    answer = {
        "around": "unknown",
        "behind": "unknown",
        "depth": depth,
        "empty_obs": "unknown",
        "scene": scene,
        "is_screen": is_screen,
        "empty_bottle_count": count,
        "single_row": False,
        "confidence": round(conf, 2),
        "reason": str(row.get("evidence", "")).strip() or "unknown",
    }
    return answer, supervised


def load_rows(sources: list) -> tuple:
    """读全部来源 CSV：只收 status=ok 行，同 image_id 保留最后一条（compare_wash 口径）。"""
    by_id, bad, total = {}, Counter(), 0
    for src in sources:
        if not Path(src).is_file():
            log.warning("[data] 来源不存在，跳过：%s", src)
            bad["missing_source"] += 1
            continue
        rows = common.read_csv(Path(src))
        total += len(rows)
        for r in rows:
            if not r.get("image_id"):
                continue
            if str(r.get("status", "")).strip().lower() != "ok":
                bad["not_ok"] += 1
                continue
            by_id[r["image_id"]] = r
    return list(by_id.values()), bad, total


def build_dataset(rows: list, delivered: set) -> tuple:
    """逐行转 sharegpt 样本。返回 (样本, image_id, 分层键, 统计, 每类监督计数)，前三者平行。"""
    samples, ids, strata, stats = [], [], [], Counter()
    per_class = {c: Counter() for c in CATEGORIES}
    for r in rows:
        answer, supervised = build_answer(r, delivered)
        if answer is None:
            stats["no_supervision"] += 1
            continue
        cp = str(r.get("canonical_path", "")).strip()
        img = common.ROOT / cp.replace("/", os.sep) if cp else None
        if img is None or not img.is_file():
            stats["image_missing"] += 1
            log.warning("[data] canonical 缺失，剔除：%s", cp or r.get("image_id"))
            continue
        # user 文本 = 问卷原文 + <image> 占位（图在文后，与推理 payload 的 parts 顺序一致）。
        samples.append({
            "messages": [
                {"role": "user", "content": vlm.PROMPT + "<image>"},
                {"role": "assistant",
                 "content": json.dumps(answer, ensure_ascii=False)},
            ],
            "images": [str(img)],
        })
        ids.append(str(r.get("image_id", "")))
        strata.append(_stratum_key(supervised))
        stats["samples"] += 1
        for c, polarity in supervised.items():
            per_class[c][polarity] += 1
    return samples, ids, strata, stats, per_class


def _stratum_key(supervised: dict) -> str:
    """分层键 = 该样本拿到监督的 (类别, 极性) 组合，保证测试集正负比例与全集一致。"""
    return "|".join(f"{c}:{p}" for c, p in sorted(supervised.items())) or "none"


NEAR_DUP_HAMMING = 6  # dHash 汉明距离 <= 此值视为同内容近重复（连拍/重编码）


def _fingerprints(samples: list) -> tuple:
    """逐图算 md5（字节级同图）与 dHash 64bit（近重复）。"""
    md5s, hashes = [], []
    for s in samples:
        p = s["images"][0]
        md5s.append(hashlib.md5(Path(p).read_bytes()).hexdigest())
        im = Image.open(p).convert("L").resize((9, 8))
        a = np.asarray(im, dtype=np.int16)
        hashes.append(np.packbits((a[:, 1:] > a[:, :-1]).flatten()))
    return md5s, np.stack(hashes)


def _content_groups(samples: list, ids: list) -> dict:
    """内容组聚类（union-find）：md5 相同 ∪ 代表间 dHash<=NEAR_DUP_HAMMING。返回 {root: [idx]}。"""
    n = len(samples)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    md5s, hashes = _fingerprints(samples)
    first = {}
    for i, h in enumerate(md5s):
        if h in first:
            union(i, first[h])
        else:
            first[h] = i
    roots = sorted({find(i) for i in range(n)})
    rep_h = hashes[roots]
    table = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    for start in range(0, len(roots), 1024):  # 分块防大矩阵爆内存
        chunk = rep_h[start:start + 1024]
        dist = table[chunk[:, None, :] ^ rep_h[None, :, :]].sum(axis=-1)
        for a, b in np.argwhere(dist <= NEAR_DUP_HAMMING):
            union(roots[start + int(a)], roots[int(b)])
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return groups


def _scene_of(sample: dict) -> str:
    return json.loads(sample["messages"][1]["content"]).get("scene", "unknown")


def split_samples(samples: list, ids: list, strata: list,
                  prev_split: dict, ratio: float, seed: int) -> tuple:
    """内容组级训练/测试切分（v2）。返回 (train, test, split_meta)。

    整组进一侧杜绝同图异名/连拍跨侧；冲突组整组剔除；每组仅留代表（image_id 最小）。
    manifest 带 content_grouped 标记的锁定名单跨轮沿用；v1 旧名单自动作废重抽。
    """
    groups = _content_groups(samples, ids)
    conflicted, reps = set(), {}
    for root, members in groups.items():
        scenes = {_scene_of(samples[m]) for m in members} - {"unknown"}
        if len(scenes) > 1:
            conflicted.add(root)
        reps[root] = min(members, key=lambda m: ids[m])
    dropped = sum(len(groups[r]) for r in conflicted)
    if conflicted:
        log.warning("[split] 标签冲突内容组 %d 个（同像素不同 scene）整组剔除，涉及 %d 行",
                    len(conflicted), dropped)
    live = [r for r in sorted(groups) if r not in conflicted]

    locked = set()
    if prev_split.get("content_grouped"):
        locked = {str(i) for i in prev_split.get("test_ids", [])}
    elif prev_split.get("test_ids"):
        log.warning("[split] v1 按 image_id 的锁定名单存在内容泄露，作废重抽（v2 内容组切分）")
    if locked:
        test_roots = [r for r in live if ids[reps[r]] in locked]
        missing = sorted(locked - {ids[reps[r]] for r in live})
        if missing:
            log.warning("[split] 锁定测试集有 %d 个代表本轮缺失/被冲突剔除，测试集缩水：%s%s",
                        len(missing), missing[:5], "..." if len(missing) > 5 else "")
    else:
        by_stratum = {}
        for r in live:
            by_stratum.setdefault(strata[reps[r]], []).append(r)
        rng = random.Random(seed)
        test_roots = []
        for key in sorted(by_stratum):
            members = by_stratum[key][:]
            rng.shuffle(members)
            test_roots += members[:math.ceil(len(members) * ratio)]
    test_set = set(test_roots)
    train = [samples[reps[r]] for r in live if r not in test_set]
    test = [samples[reps[r]] for r in live if r in test_set]
    meta = {
        "locked_at": prev_split.get("locked_at") if locked else time.strftime("%Y-%m-%d %H:%M:%S"),
        "test_ratio": ratio,
        "seed": seed,
        "stratify": "supervision_polarity",
        "content_grouped": True,
        "near_dup_hamming": NEAR_DUP_HAMMING,
        "content_groups": len(groups),
        "conflicted_groups": len(conflicted),
        "dropped_conflict_rows": dropped,
        "representatives_only": True,
        "test_ids": sorted(ids[reps[r]] for r in test_roots),
    }
    log.info("[split] 内容组 %d（冲突剔除 %d 组/%d 行）→ 测试 %d / 训练 %d（每组留代表，ratio=%.2f seed=%d）",
             len(groups), len(conflicted), dropped, len(test), len(train), ratio, seed)
    return train, test, meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Data_Cleaning ⑥SFT 数据构建（累积回放 + 问卷同源）")
    ap.add_argument("--categories", nargs="+", choices=list(CATEGORIES), default=None,
                    help="全部已交付类别（不是本轮新类）；manifest 存在时自动并入历史类别")
    ap.add_argument("--csv", action="append", default=None,
                    help="伪标签 CSV 来源（可多次传）；缺省且无 manifest 时用总账 wash_pseudo.csv")
    ap.add_argument("--out", default=None, help="输出目录（默认 outputs/sft）")
    ap.add_argument("--fresh", action="store_true",
                    help="忽略已有 manifest，类别/来源从零开始（重开实验用；测试集锁定一并重置）")
    ap.add_argument("--test-ratio", type=float, default=0.1,
                    help="首次切分的测试集比例（默认 0.1）；manifest 已锁定时不生效")
    ap.add_argument("--split-seed", type=int, default=42,
                    help="首次切分的随机种子（默认 42）；manifest 已锁定时不生效")
    ap.add_argument("--dry-run", action="store_true", help="只统计不写文件")
    ap.add_argument("--log-level", default="info",
                    choices=["debug", "info", "warning", "error", "quiet"])
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    setup_logging(args.log_level)

    out_dir = Path(args.out) if args.out else SFT_DIR
    manifest_path = out_dir / MANIFEST_NAME
    prev = {}
    if manifest_path.is_file() and not args.fresh:
        with open(manifest_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
    elif args.fresh and manifest_path.is_file():
        log.warning("[manifest] --fresh：忽略历史 manifest（类别/来源从零开始）")

    # 累积回放：类别与来源都取并集，旧类数据每次全量重建，绝不只训新类。
    old_cats = [c for c in prev.get("categories", []) if c in CATEGORIES]
    new_cats = list(args.categories or [])
    delivered = set(old_cats) | set(new_cats)
    if not delivered:
        log.error("[config] 首次运行必须 --categories 指定已交付类别（可选：%s）",
                  "/".join(CATEGORIES))
        return 2
    added_cats = sorted(delivered - set(old_cats))
    if old_cats:
        log.info("[replay] manifest 自动并入历史已交付类别：%s（本次新增：%s）",
                 sorted(old_cats), added_cats or "无，仅重建")

    old_srcs = [str(Path(s)) for s in prev.get("sources", [])]
    new_srcs = [str(Path(s).resolve()) for s in (args.csv or [])]
    if not new_srcs and not old_srcs:
        new_srcs = [str(common.OUTPUTS / "wash_pseudo.csv")]
    sources = list(dict.fromkeys(old_srcs + new_srcs))  # 保序去重
    added_srcs = [s for s in sources if s not in old_srcs]

    prompt_md5 = hashlib.md5(vlm.PROMPT.encode("utf-8")).hexdigest()
    if prev.get("prompt_version") and prev["prompt_version"] != vlm.PROMPT_VERSION:
        log.warning("[prompt] 问卷版本变化：%s -> %s，全部样本按新问卷重建（同源保证）",
                    prev["prompt_version"], vlm.PROMPT_VERSION)
    log.info("[prompt] 问卷=%s md5=%s（与 audit 推理同源）", vlm.PROMPT_VERSION, prompt_md5[:12])

    rows, bad, total = load_rows(sources)
    log.info("[data] 来源 %d 个共 %d 行 → status=ok 去重后 %d 行（剔除 %s）",
             len(sources), total, len(rows), dict(bad) or "无")
    samples, ids, strata, stats, per_class = build_dataset(rows, delivered)
    train, test, split_meta = split_samples(samples, ids, strata,
                                            prev.get("split", {}),
                                            args.test_ratio, args.split_seed)

    print("=" * 60)
    print(f"已交付类别：{[CAT_LABEL[c] for c in sorted(delivered)]}")
    print(f"样本数：{stats['samples']}（无监督排除 {stats['no_supervision']}，"
          f"图缺失剔除 {stats['image_missing']}）")
    print(f"切分：训练 {len(train)} / 测试 {len(test)}（测试集名单锁进 manifest，跨轮不变）")
    print("每类监督计数（pos/neg，回放平衡看这里）：")
    for c in sorted(delivered):
        print(f"  {CAT_LABEL[c]:10s}: {dict(per_class[c])}")
    if args.dry_run:
        print(f"[DRY-RUN] 不写文件。正式运行将落：{out_dir / DATASET_NAME}（全量）"
              f" + sft_train.json + sft_test.json")
        return 0
    if not samples:
        log.error("[data] 0 个可用样本，不写产物（检查类别三态分布与 canonical 路径）")
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)

    def _dump(name: str, data: list) -> Path:
        p = out_dir / name
        tmp = p.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, p)
        return p

    ds_path = _dump(DATASET_NAME, samples)          # 全量留档（数据血统）
    train_path = _dump("sft_train.json", train)     # 训练注册指向这里
    test_path = _dump("sft_test.json", test)        # 只供 eval_sft.py，严禁进训练

    # LLaMA-Factory 注册片段：拷进 llama-factory/data/dataset_info.json 即可用
    # dataset: xundian_sft 训练（file_name 为绝对路径，跨目录可加载）。
    # xundian_sft_test 仅为查数方便注册，绝不可选进训练数据集。
    def _entry(path: Path) -> dict:
        return {
            "file_name": str(path.resolve()),
            "formatting": "sharegpt",
            "columns": {"messages": "messages", "images": "images"},
            "tags": {"role_tag": "role", "content_tag": "content",
                     "user_tag": "user", "assistant_tag": "assistant"},
        }

    snippet = {DATASET_KEY: _entry(train_path), TEST_DATASET_KEY: _entry(test_path)}
    with open(out_dir / SNIPPET_NAME, "w", encoding="utf-8") as f:
        json.dump(snippet, f, ensure_ascii=False, indent=2)

    history = list(prev.get("history", []))
    history.append({
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "command": sys.argv,
        "categories": sorted(delivered),
        "added_categories": added_cats,
        "added_sources": added_srcs,
        "samples": stats["samples"],
        "train_samples": len(train),
        "test_samples": len(test),
        "per_class": {c: dict(per_class[c]) for c in sorted(delivered)},
        "prompt_version": vlm.PROMPT_VERSION,
    })
    manifest = {
        "prompt_version": vlm.PROMPT_VERSION,
        "prompt_md5": prompt_md5,
        "categories": sorted(delivered),
        "sources": sources,
        "dataset_file": str(ds_path.resolve()),
        "train_file": str(train_path.resolve()),
        "test_file": str(test_path.resolve()),
        "samples": stats["samples"],
        "train_samples": len(train),
        "test_samples": len(test),
        "per_class": {c: dict(per_class[c]) for c in sorted(delivered)},
        "split": split_meta,
        "history": history,
    }
    tmp = manifest_path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    os.replace(tmp, manifest_path)

    print(f"训练集    : {train_path}（{len(train)} 样本，注册名 {DATASET_KEY}）")
    print(f"测试集    : {test_path}（{len(test)} 样本，只供 eval_sft.py，严禁进训练）")
    print(f"全量留档  : {ds_path}")
    print(f"注册片段  : {out_dir / SNIPPET_NAME}（拷进 llama-factory/data/dataset_info.json）")
    print(f"回放台账  : {manifest_path}（下次运行自动并入旧类；测试集名单已锁定）")
    print("提醒：每轮从原始基座重新 QLoRA（勿在上轮 merge 产物上续训）；"
          "测试集只在最终验收时跑一次，中途调参不得看测试集指标。")
    common.bump_summary("step6_sft", {
        "categories": sorted(delivered),
        "samples": stats["samples"],
        "train_samples": len(train),
        "test_samples": len(test),
        "per_class": {c: dict(per_class[c]) for c in sorted(delivered)},
        "prompt_version": vlm.PROMPT_VERSION,
        "dataset": str(ds_path), "out_dir": str(out_dir),
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())