"""用与 Round 7 训练、业务推理完全相同的问卷评估锁定集。此处是教师标签一致率。"""
import argparse
import json
from collections import Counter
from pathlib import Path

from PIL import Image
import common
import wash_v5 as wash
from audit import round7 as spec
from audit.config import Config

KEYS = ("scene", "depth", "is_screen", "other_beverage_present")


def metrics(rows):
    n = len(rows)
    result = {"prompt_version": spec.VERSION, "total": n,
              "status": dict(Counter(r["status"] for r in rows)),
              "valid_rate": sum(r["status"] == "ok" for r in rows) / n if n else None,
              "issues": dict(Counter(k for r in rows for k in r["issues"])),
              "observation_invalid": {k: sum(not spec.valid_text(r["pred"].get(k)) for r in rows)
                                      for k in spec.OBS}}
    for k in KEYS:
        pairs = [(r["truth"][k], r["pred"].get(k) if r["status"] == "ok" else None)
                 for r in rows if k == "is_screen" or not r["truth"]["is_screen"]]
        known = [(t, p) for t, p in pairs if t != "unknown"]
        judged = [(t, p) for t, p in known if p not in (None, "unknown")]
        result[k] = {"known": len(known), "judged": len(judged),
                     "abstain": len(known) - len(judged),
                     "agreement": sum(t == p for t, p in judged) / len(judged) if judged else None,
                     "pairs": dict(Counter(f"{t}->{p}" for t, p in pairs))}
    positives = [r for r in rows if not r["truth"]["is_screen"]
                 and spec.scene_error(r["truth"]["scene"]) is True]
    detected = sum(r["status"] == "ok" and spec.scene_error(r["pred"]["scene"]) is True for r in positives)
    result["scene_recall_including_abstain"] = detected / len(positives) if positives else None
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test", type=Path, default=common.OUTPUTS / "sft_gpt_v5/sft_test.json")
    ap.add_argument("--out", type=Path, default=common.OUTPUTS / "eval/round7_v5")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    data = json.loads(args.test.read_text())
    if not data:
        ap.error("测试集为空")
    for item in data:
        q, a = item["messages"]
        if q["content"] != spec.PROMPT + "<image>" or spec.errors(json.loads(a["content"])):
            ap.error("问卷或答案与 Round 7 不匹配")
    if args.dry_run:
        print("已校验", len(data), "条测试数据，未加载模型")
        return 0
    client = spec.Round7Client(Config.load().get("vlm", {}))
    if not client.available():
        ap.error("请先启动 Round 7 模型服务")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with (args.out / "predictions.jsonl").open("x", encoding="utf8") as f:
        for item in data:
            with Image.open(item["images"][0]) as im:
                answer = client.judge(im.convert("RGB"))
            pred = {k: answer[k] for k in spec.FIELDS if k in answer}
            row = dict(path=item["images"][0], truth=json.loads(item["messages"][1]["content"]),
                       pred=pred, status=answer["status"], issues=answer.get("issues", []),
                       raw=answer.get("raw", ""))
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    report = metrics(rows)
    wash.write_json(args.out / "metrics.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
