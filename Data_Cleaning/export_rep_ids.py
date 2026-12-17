# -*- coding: utf-8 -*-
"""Data_Cleaning 代表图清单：按内容组去重后，每组导出一个 image_id 供 step5 只洗代表图。

为什么需要
----------
step6 训练只用每个内容组（md5 相同 ∪ dHash<=6）的一个代表，重复副本洗了也会被丢弃。
全量洗 8k+ 行实际有效信息只有约 3k 张不同照片；先导出代表清单、再用
step5 --ids-file 只洗这些图，可省约 60% 调用费用，且产物天然无重复、无"同图不同标签"冲突组。

口径同源（关键）
----------------
聚组与选代表直接 import step6_build_sft 的 _content_groups / 代表规则（image_id 最小），
不另写一套指纹逻辑；step6 收到代表图 CSV 后再聚组仍是每组一张。

用法
----
    python export_rep_ids.py                       # 来源=outputs/sft/manifest.json 的 sources（无则总账）
    python export_rep_ids.py --csv outputs/runs/<目录>/increment.csv
    python export_rep_ids.py --out outputs/wash_rep_ids.txt
产物：每行一个 image_id（# 注释行记录来源与统计），供 step5 --ids-file 使用。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import common

sys.path.insert(0, str(common.AUDIT))
import step6_build_sft as S6                      # noqa: E402
from audit.logutil import get_logger, setup_logging   # noqa: E402

log = get_logger("rep_ids")

MANIFEST = common.OUTPUTS / "sft" / "manifest.json"
DEFAULT_OUT = common.OUTPUTS / "wash_rep_ids.txt"


def main() -> int:
    ap = argparse.ArgumentParser(description="导出内容组代表 image_id 清单（供 step5 --ids-file）")
    ap.add_argument("--csv", action="append", default=None,
                    help="伪标签 CSV 来源（可多次传）；缺省读 outputs/sft/manifest.json 的 sources，再缺省总账")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="输出名单路径")
    ap.add_argument("--log-level", default="info", choices=["debug", "info", "warning", "error", "quiet"])
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    setup_logging(args.log_level)

    sources = [str(Path(p).resolve()) for p in (args.csv or [])]
    if not sources:
        if MANIFEST.is_file():
            sources = [str(Path(s)) for s in json.load(open(MANIFEST, encoding="utf-8")).get("sources", [])]
            log.info("[src] 来源取自 %s", MANIFEST)
        if not sources:
            sources = [str(common.OUTPUTS / "wash_pseudo.csv")]
    rows, bad, total = S6.load_rows(sources)
    log.info("[src] 来源 %d 个共 %d 行 → status=ok 去重后 %d 行（剔除 %s）",
             len(sources), total, len(rows), dict(bad) or "无")
    if not rows:
        log.error("[src] 没有可用行，检查来源 CSV")
        return 2

    # 不看标签，对所有 ok 行按图聚组（与 step6 同一指纹口径）。
    samples, ids, kept = [], [], []
    for r in rows:
        cp = str(r.get("canonical_path", "")).strip()
        img = common.ROOT / cp.replace("/", os.sep) if cp else None
        if img is None or not img.is_file():
            continue
        samples.append({"images": [str(img)], "messages": [{"role": "a", "content": "{}"}]})
        ids.append(str(r.get("image_id", "")))
        kept.append(r)
    groups = S6._content_groups(samples, ids)
    reps = sorted(min(g, key=lambda m: ids[m]) for g in groups.values())   # 代表规则与 step6 一致
    rep_rows = [kept[i] for i in reps]

    sizes = Counter(len(g) for g in groups.values())
    log.info("[group] %d 行 → %d 个内容组（单张组 %d，最大组 %d 张）→ 代表 %d 张",
             len(samples), len(groups), sizes[1], max(sizes), len(rep_rows))
    print("代表的 stratum 分布：")
    for k, v in Counter(r.get("stratum") for r in rep_rows).most_common():
        print(f"  {k:14s}: {v}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(f"# 内容组代表清单：{len(samples)} 行 → {len(groups)} 组 → {len(rep_rows)} 代表\n")
        f.write(f"# 来源：{'; '.join(sources)}\n")
        f.write("# 口径：md5 相同 ∪ dHash<=%d，代表=image_id 最小（与 step6 同源）\n" % S6.NEAR_DUP_HAMMING)
        for i in reps:
            f.write(ids[i] + "\n")
    print(f"已写出 {len(rep_rows)} 个 image_id → {out}")
    print("下一步：python step5_vlm_pseudo.py --ids-file <此文件> --tag <新tag> ...；中断后重跑同一命令即可续洗")
    return 0


if __name__ == "__main__":
    sys.exit(main())
