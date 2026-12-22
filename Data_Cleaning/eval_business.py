"""离线稽查评估，不加载模型。必须传入全量结果，不能只传稽查名单。

python eval_business.py --predictions predictions.csv --labels 人工复核.csv
按文件名精确关联。人工判定填“摆拍”或“非摆拍”，空白和“无法判断”不算负例。
也可直接在全量结果中填写人工判定并省略 --labels。只复核名单无法估计整体漏检。
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

TRUTH = {"摆拍": True, "是": True, "1": True, "yes": True,
         "非摆拍": False, "否": False, "0": False, "no": False,
         "": None, "无法判断": None, "unknown": None, "待复核": None}


def read_rows(path, *fields):
    items = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"文件名", *fields}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path} 需要列 {sorted(required)}")
        for row in reader:
            name = (row["文件名"] or "").strip()
            if not name or name in items:
                raise ValueError(f"{path} 第 {reader.line_num} 行文件名为空或重复 {name}")
            items[name] = row
    return items


def ratio(n, d):
    return n / d if d else None


def evaluate(predictions, labels=None):
    rows = read_rows(predictions, "稽查结论", "是否进入稽查名单")
    reviews = read_rows(labels or predictions, "人工判定")
    truth = {}
    for name, row in reviews.items():
        value = (row["人工判定"] or "").strip().lower()
        if value not in TRUTH:
            raise ValueError(f"{name} 人工判定无效 {value!r}")
        truth[name] = TRUTH[value]
    counts = Counter()
    pushed = set()
    for name, row in rows.items():
        decision = row["稽查结论"]
        if decision not in ("疑似摆拍", "待人工复核", "处理失败", "预筛拦下", "不入名单"):
            raise ValueError(f"{name} 稽查结论无效或未启用 {decision!r}")
        expected = "是" if decision == "疑似摆拍" else "否"
        if row["是否进入稽查名单"] != expected:
            raise ValueError(f"{name} 稽查结论与入名单标记不一致")
        counts[decision] += 1
        if decision == "疑似摆拍":
            pushed.add(name)
    reviewed = {name for name in rows if truth.get(name) is not None}
    positives = {name for name in reviewed if truth[name]}
    checked = len(pushed & reviewed)
    tp = len(pushed & positives)
    precision = ratio(tp, checked)
    outside = reviewed - pushed
    return {
        "全量图片数": len(rows), "稽查名单数": len(pushed),
        "名单已明确复核数": checked, "名单未明确复核数": len(pushed) - checked,
        "名单复核覆盖率": ratio(checked, len(pushed)),
        "名单真摆拍数": tp, "名单误报数": checked - tp,
        "已复核名单精确率": precision,
        "已复核名单精确率达到60%": precision >= 0.60 if checked else None,
        "名单外已明确复核数": len(outside), "已知摆拍总数": len(positives),
        "名单外已知摆拍数": len(positives) - tp,
        "已知摆拍保留率": ratio(tp, len(positives)) if outside else None,
        "待人工复核数": counts["待人工复核"], "处理失败数": counts["处理失败"],
        "预筛拦下数": counts["预筛拦下"], "人工表未匹配文件数": len(reviews.keys() - rows.keys()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", required=True, type=Path, help="全量预测 CSV")
    ap.add_argument("--labels", type=Path, help="含文件名和人工判定两列的 CSV")
    args = ap.parse_args()
    try:
        report = evaluate(args.predictions, args.labels)
    except (ValueError, OSError, csv.Error) as e:
        ap.error(str(e))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
