"""Round 7：从已校验的 wash_v5 流水构建训练集。绝不回放历史标签或覆盖纵深。"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import common
import wash_v5 as wash
from audit import round7 as spec

OUT = common.OUTPUTS / "sft_gpt_v5"
LOCK = common.OUTPUTS / "sft_gpt_v2" / "manifest.json"
EXCLUDE = common.OUTPUTS / "exclude_stitched.txt"


def sample(row, attempt):
    answer, bad = spec.from_wash(attempt["parsed"])
    if bad:
        raise ValueError(str(bad))
    return {
        "messages": [{"role": "user", "content": spec.PROMPT + "<image>"},
                     {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)}],
        "images": [str((common.ROOT / row["canonical_path"]).resolve())],
    }


def split(work, good, locked_ids, exclude, group_fn):
    """先对整个工作清单分组，再剔除无效行。即使锁定的代表无效，整组仍不得流入训练。"""
    ids = [r["image_id"] for r in work]
    if not locked_ids or not locked_ids.issubset(set(ids)):
        raise ValueError("历史测试清单为空或未完整映射到当前工作清单")
    refs = [{"images": [str(common.ROOT / r["canonical_path"])]} for r in work]
    groups = group_fn(refs, ids)
    valid = {r["image_id"]: r for r in good if r["image_id"] not in exclude}
    train, test, conflicts, held_out = [], [], [], set()
    for members in groups.values():
        group = {ids[i] for i in members}
        locked = group & locked_ids
        if locked:
            held_out.update(group)
        candidates = sorted(group & valid.keys())
        if not candidates:
            continue
        labels = ("pseudo_scene", "pseudo_depth", "pseudo_screen", "pseudo_other_beverage", "scene")
        clash = [k for k in labels if len({valid[i][k] for i in candidates} - {"", "unknown"}) > 1]
        if clash:
            conflicts.append({"ids": sorted(group), "fields": clash})
            continue
        if locked:
            # 不用同组另一张冒充缺失的锁定样本。
            test.extend(sorted(locked & valid.keys()))
        else:
            train.append(candidates[0])
    if held_out.intersection(train):
        raise RuntimeError("锁定测试图泄漏")
    return train, test, {
        "content_grouped": True, "content_groups": len(groups), "representatives_only": True,
        "locked_ids": sorted(locked_ids), "test_ids": sorted(test),
        "missing_locked_ids": sorted(locked_ids - set(test)), "held_out_members": len(held_out),
        "conflicted_groups": len(conflicts), "conflicts": conflicts,
    }


def build(args, group_fn, threshold):
    work, api, contract = wash.inputs()
    latest = wash.load_attempts(work, contract)
    report, good = wash.summary(work, latest, publish=args.build)
    if report["pending"]:
        raise ValueError("全量清洗尚未结束，请先执行第 5 步 --run")
    if len(good) != len(work) and not args.exclude_invalid:
        raise ValueError("仍有未通过校验的行，请先查看 review_v5.csv，重试或确认排除后使用 --exclude-invalid")
    previous = json.loads(LOCK.read_text())["split"]
    if not previous.get("content_grouped") or previous.get("near_dup_hamming") != threshold:
        raise ValueError("历史锁定测试集的分组策略不兼容")
    locked_ids = set(previous["test_ids"])
    exclude = {line.split("#")[0].strip() for line in EXCLUDE.read_text().splitlines()} - {""}
    train, test, meta = split(work, good, locked_ids, exclude, group_fn)
    meta.update(near_dup_hamming=threshold, lock_from=str(LOCK))
    print(f"训练 {len(train)}，测试 {len(test)}，历史锁定 {len(locked_ids)}，"
          f"锁定样本缺失 {len(meta['missing_locked_ids'])}，冲突组 {meta['conflicted_groups']}")
    if not train or not test:
        raise ValueError("训练集或测试集为空，停止构建")
    rows = {r["image_id"]: r for r in good}
    sets = {"train": train, "test": test}
    samples = {k: [sample(rows[i], latest[i]) for i in ids] for k, ids in sets.items()}
    if not args.build:
        print("预检结束，未写 SFT 文件")
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    snippet, counts = {}, {}
    for k, ids in sets.items():
        path = OUT / f"sft_{k}.json"
        wash.write_json(path, samples[k])
        snippet["xundian_round7_" + k] = {
            "file_name": str(path), "formatting": "sharegpt",
            "columns": {"messages": "messages", "images": "images"},
            "tags": {"role_tag": "role", "content_tag": "content",
                     "user_tag": "user", "assistant_tag": "assistant"}}
        counts[k] = {c: dict(Counter(str(rows[i][c]) for i in ids))
                     for c in ("scene", "pseudo_depth", "pseudo_screen", "pseudo_other_beverage")}
    wash.write_json(OUT / "dataset_info_snippet.json", snippet)
    # 只导出训练侧；保留空的 pseudo_empty 以兼容已有 DINOv2 读取器。
    wash.write_table(OUT / "head_train.csv", (rows[i] for i in train), wash.COLUMNS)
    wash.write_json(OUT / "manifest.json", {
        "prompt_version": spec.VERSION, "wash": contract, "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sources": [str(wash.ROOT / wash.CSV)], "ledger_sha256": wash.digest((wash.ROOT / wash.LEDGER).read_bytes()),
        "categories": ["scene", "depth", "screen", "other_beverage"], "train_samples": len(train),
        "test_samples": len(test), "train_ids": train, "test_order": test, "split": meta,
        "excluded_stitched": len(exclude & rows.keys()), "excluded_invalid": len(work)-len(good),
        "distributions": counts})
    print("已生成", OUT, "；仅 xundian_round7_train 用于训练。")
    return 0


def main(group_fn, threshold):
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", help="仅检查，默认不写训练集")
    group.add_argument("--build", action="store_true", help="已检查质量报告，生成独立 SFT 产物")
    ap.add_argument("--exclude-invalid", action="store_true", help="排除失败或无效记录，不把它们当成负例")
    args = ap.parse_args()
    if not (wash.ROOT / wash.LEDGER).exists():
        ap.error("未找到 wash_v5 流水，请先清洗")
    with wash.locked():
        try:
            return build(args, group_fn, threshold)
        except ValueError as exc:
            ap.error(str(exc))
