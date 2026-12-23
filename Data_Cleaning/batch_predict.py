# -*- coding: utf8 -*-
"""批量预测：对一个文件夹里的图片逐张跑端到端链路，输出逐图结论 CSV。

与 eval_compare.py 同一套链路接线和 VLM 客户端口径（复用其 make_pipeline），
区别只在于输入是没有真值的新图片，因此只输出判断，不算指标。

全量 CSV 保留视觉字段及独立稽查结果，另写 <文件名>_suspected.csv 供人工核查。
“路由”仅描述原视觉链路，不得作为业务处罚依据。人工判定留空，复核后可运行 eval_business.py。

两种口径（同一张 CSV 里并列，便于对照）：
- after（微调后）：四类预筛头 + 微调 VLM（merged）+ 补偿关闭 —— 候选上线口径
- before（微调前）：预筛头未训全放行 + 原始基座 VLM + 现网补偿 —— 现网口径
默认复用当前服务，仅预测 after；显式 --compare-before 才切换基座并运行额外的对比实验。
business.mode=unified 时，候选图的“他牌复核”读取同一回答，耗时列为 0，已计入单图耗时。
“有其他品牌饮料”含外观充分支持的疑似其他饮料。切回 dual 可复现 V1 双问卷。

用法：
    python batch_predict.py --image-dir ../test --out ../test/predictions.csv
    python batch_predict.py --image-dir ../test --skip-before      # 只跑微调后口径，不切模型
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import eval_compare as E
from audit.logutil import setup_logging

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

COLUMNS = [
    "文件名", "图片宽", "图片高", "模糊", "拼接图", "摩尔纹",
    "链路结论", "命中的全部问题", "置信度", "路由",
    "是否被预筛拦下", "预筛分数_场景错误", "预筛分数_纵深不足", "预筛分数_空瓶", "预筛分数_拍屏",
    "VLM场景", "VLM纵深", "VLM空瓶数量", "VLM是否拍屏", "VLM判断依据",
    "降级环节", "单图耗时_秒",
    "首轮状态", "场景异常", "场景为other", "进入他牌复核", "他牌复核状态",
    "有其他品牌饮料", "他牌饮料类型", "他牌饮料位置", "他牌判断依据", "他牌复核耗时_秒",
    "稽查结论", "是否进入稽查名单", "稽查依据", "规则版本", "专项问卷版本", "人工判定",
    "微调前_链路结论", "微调前_命中的全部问题", "微调前_置信度", "微调前_VLM判断依据",
]


# 预筛分数键 = heads.npz 的类别名（与 CAT_SHORT 只在纵深一类不同）
PSEUDO = {"scene": "scene_error", "depth": "depth_insufficient",
         "empty": "empty_bottle", "screen": "screen"}


def _fmt_scores(scores: dict, short: str) -> str:
    v = scores.get(PSEUDO[short])
    return "" if v is None else f"{v:.3f}"


def _one(pipe, path: Path) -> dict:
    try:
        res = pipe.run(str(path))
    except Exception as exc:
        print(f"[error] {path.name}: {exc}", file=sys.stderr)
        res = {"status": "error", "error": str(exc)}
    row = {c: "" for c in COLUMNS}
    row["文件名"] = path.name
    if res.get("status") != "ok":
        row.update({"链路结论": "处理失败", "路由": "human", "首轮状态": "error",
                    "稽查结论": "处理失败", "是否进入稽查名单": "否",
                    "稽查依据": res.get("error", "")})
        row["VLM判断依据"] = res.get("error", "")
        return row
    st, v = res.get("stages", {}), res.get("verdict", {})
    q = st.get("quality", {})
    row.update({
        "图片宽": q.get("width", ""), "图片高": q.get("height", ""),
        "模糊": "是" if q.get("blurry") else "否",
        "拼接图": "是" if q.get("composite") else "否",
        "摩尔纹": "是" if q.get("moire") else "否",
        "链路结论": v.get("label_main", ""),
        "命中的全部问题": "、".join(v.get("label_all") or []),
        "置信度": v.get("confidence", ""),
        "路由": v.get("route", ""),
        "VLM判断依据": v.get("reason", ""),
        "降级环节": "；".join(res.get("degraded") or []),
        "单图耗时_秒": res.get("timings", {}).get("total", ""),
    })
    ps = st.get("prescreen", {})
    row["是否被预筛拦下"] = "是" if st.get("vlm", {}).get("status") == "prescreen_filtered" else "否"
    sc = ps.get("scores", {}) or {}
    row["预筛分数_场景错误"] = _fmt_scores(sc, "scene")
    row["预筛分数_纵深不足"] = _fmt_scores(sc, "depth")
    row["预筛分数_空瓶"] = _fmt_scores(sc, "empty")
    row["预筛分数_拍屏"] = _fmt_scores(sc, "screen")
    vl = st.get("vlm", {})
    if vl.get("status") == "ok":
        cnt = vl.get("empty_bottle_count", -1)
        row.update({
            "VLM场景": vl.get("scene", ""),
            "VLM纵深": {"yes": "足够", "no": "不足", "unknown": "无法判断"}.get(str(vl.get("depth")), vl.get("depth", "")),
            "VLM空瓶数量": cnt if isinstance(cnt, int) and cnt >= 0 else "无法判断",
            "VLM是否拍屏": "是" if vl.get("is_screen") else "否",
        })
    biz = res.get("business", {})
    bev = st.get("beverage", {})
    decision = biz.get("decision", "disabled")
    known = (vl.get("status") == "ok" and vl.get("scene_known")
             and not vl.get("is_screen") and vl.get("scene") != "screen")
    if known:
        row["场景异常"] = "是" if vl.get("scene_error") else "否"
        row["场景为other"] = "是" if vl.get("scene") == "other" else "否"
    row.update({
        "首轮状态": vl.get("status", ""),
        "进入他牌复核": "是" if biz.get("candidate") else "否",
        "他牌复核状态": bev.get("status", "skipped"),
        "有其他品牌饮料": {"yes": "是", "no": "否", "unknown": "无法判断"}.get(
            bev.get("other_beverage_present"), "无法判断" if biz.get("candidate") else ""),
        "他牌饮料类型": bev.get("other_beverage_type", ""),
        "他牌饮料位置": bev.get("other_beverage_position", ""),
        "他牌判断依据": bev.get("error") or bev.get("evidence", ""),
        "他牌复核耗时_秒": res.get("timings", {}).get("beverage", ""),
        "稽查结论": {"suspected": "疑似摆拍", "review": "待人工复核", "failed": "处理失败",
                     "filtered": "预筛拦下", "excluded": "不入名单", "disabled": "未启用"}[decision],
        "是否进入稽查名单": "是" if biz.get("suspected") else "否",
        "稽查依据": biz.get("reason", ""),
        "规则版本": biz.get("version", ""),
        "专项问卷版本": bev.get("prompt_version", ""),
    })
    if getattr(pipe, "round7", False):
        row["VLM空瓶数量"] = row["预筛分数_空瓶"] = ""
    return row


def write_results(rows, out, suspected_out):
    suspects = [row for row in rows if row["是否进入稽查名单"] == "是"]
    for dest, selected in ((out, rows), (suspected_out, suspects)):
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(selected)
        print(f"[done] {len(selected)} 张 → {dest}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="文件夹批量端到端预测 → CSV")
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--out", default=None, help="缺省 <image-dir>/predictions.csv")
    ap.add_argument("--suspected-out", type=Path, help="稽查名单，缺省 <out文件名>_suspected.csv")
    ap.add_argument("--merged", default=None, help="指定并启动微调模型；--skip-before 时只复用当前服务")
    ap.add_argument("--heads", default=None, help="四类预筛头 heads.npz；缺省沿用 eval_compare 默认")
    comparison = ap.add_mutually_exclusive_group()
    comparison.add_argument("--skip-before", action="store_true", help="仅用当前服务，不启动或切换模型")
    comparison.add_argument("--compare-before", action="store_true", help="额外切换到基座模型对比，再恢复微调服务")
    ap.add_argument("--round7", action="store_true", help="使用 wash_v5 问卷，需已加载 Round 7 权重")
    ap.add_argument("--log-level", default="warning")
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    setup_logging(args.log_level)

    img_dir = Path(args.image_dir).resolve()
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT and p.is_file())
    if not images:
        print(f"[error] {img_dir} 下没有图片")
        return 2
    out = Path(args.out) if args.out else img_dir / "predictions.csv"

    suspected_out = args.suspected_out or out.with_name(out.stem + "_suspected.csv")
    if out.resolve() == suspected_out.resolve() or (
            out.exists() and suspected_out.exists() and out.samefile(suspected_out)):
        ap.error("全量结果和稽查名单不能使用同一个文件")
    if any(dest.resolve() in images for dest in (out, suspected_out)):
        ap.error("输出路径不能覆盖输入照片")

    if args.round7 and args.compare_before:
        ap.error("Round 7 不做旧版四类对比；请使用 eval_round7.py")
    if args.merged:
        E.MERGED = Path(args.merged)
    if args.heads:
        E.HEADS = Path(args.heads)
    cats = E.head_categories(E.HEADS)

    # ---- 微调后口径 ----
    if args.compare_before or (args.merged and not args.skip_before):
        E.start_serving(E.MERGED)        # 保证服务加载的是微调模型
    pipe = E.make_pipeline("after", cats, business=True, round7=args.round7)
    rows = []
    t0 = time.time()
    for i, p in enumerate(images, 1):
        rows.append(_one(pipe, p))
        print(f"[after] {i}/{len(images)} {p.name} -> {rows[-1]['链路结论']}", flush=True)
    print(f"[after] 完成，{time.time() - t0:.0f}s", flush=True)

    # ---- 微调前口径（切基座，跑完切回微调模型常驻）----
    if args.compare_before:
        try:
            E.start_serving(None)
            pipe_b = E.make_pipeline("before", cats)
            for i, p in enumerate(images, 1):
                rb = _one(pipe_b, p)
                rows[i - 1].update({
                    "微调前_链路结论": rb["链路结论"],
                    "微调前_命中的全部问题": rb["命中的全部问题"],
                    "微调前_置信度": rb["置信度"],
                    "微调前_VLM判断依据": rb["VLM判断依据"],
                })
                print(f"[before] {i}/{len(images)} {p.name} -> {rb['链路结论']}", flush=True)
        finally:
            E.start_serving(E.MERGED)

    write_results(rows, out, suspected_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
