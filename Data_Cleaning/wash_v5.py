"""wash_v5 独立流水账。只读原工作清单，保留每次响应，允许从中断处继续。"""
import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
import sys
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from PIL import Image

import common

sys.path.insert(0, str(common.AUDIT))
from audit import round7 as spec

ROOT = common.OUTPUTS / "wash_v5"
LEDGER = "wash_pseudo_raw_v5.jsonl"
CSV = "wash_pseudo_v5.csv"
BASE = ("image_id", "image_path", "canonical_path", "stratum")
COLUMNS = (*BASE, *spec.WASH_FIELDS, "empty_bottle", "pseudo_empty", "pseudo_scene",
           "pseudo_depth", "pseudo_screen", "pseudo_other_beverage", "scene_disagree",
           "missing_fields", "label_source", "model", "prompt_version", "status", "error", "washed_at")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def put(path, text):
    with tempfile.NamedTemporaryFile("w", encoding="utf8", newline="", dir=path.parent, delete=False) as f:
        f.write(text)
    os.replace(f.name, path)


def write_json(path, value):
    put(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_table(path, items, fields):
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(items)
    put(path, "\ufeff" + f.getvalue())


@contextmanager
def locked():
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "wash_v5.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("另一个 v5 清洗、检查或构建进程正在运行。")
        yield


def inputs():
    cfg = common.load_config()["wash"]
    if cfg["prompt_version"] != spec.WASH_VERSION:
        raise ValueError("清洗配置与问卷版本不符")
    work = common.read_csv(common.WORKLIST_PATH)
    ids = {r["image_id"] for r in work}
    if not work or "" in ids or len(ids) != len(work):
        raise ValueError("工作清单为空、缺 ID 或有重复")
    if len(work) != cfg["sample"]["total"]:
        raise ValueError("工作清单数量与计划总量不符，未发出请求")
    canon = common.CANONICAL.resolve()
    for r in work:
        path = (common.ROOT / r["canonical_path"]).resolve()
        if canon not in path.parents or not path.is_file() or not path.stat().st_size:
            raise ValueError("图片不可用 " + r["image_id"])
    api = cfg["api"].copy()
    contract = {
        "version": spec.WASH_VERSION, "target": spec.VERSION, "count": len(work),
        "worklist_sha256": digest(common.WORKLIST_PATH.read_bytes()),
        "teacher_sha256": digest(spec.WASH_PROMPT.encode()),
        "student_sha256": digest(spec.PROMPT.encode()),
        "api": {k: api.get(k) for k in ("base_url", "model", "temperature", "image_max_side",
                                         "max_tokens", "reasoning_effort", "enable_thinking")}}
    return work, api, contract


def tri(d):
    screen = d["is_screen"]
    return {"pseudo_screen": int(screen),
            "pseudo_scene": "" if screen or d["scene"] == "unknown" else int(spec.scene_error(d["scene"])),
            "pseudo_depth": "" if screen else {"yes": 0, "no": 1}.get(d["depth"], ""),
            "pseudo_other_beverage": "" if screen else {"yes": 1, "no": 0}.get(d["other_beverage_present"], "")}


def record(source, attempt):
    row = {k: source[k] for k in BASE}
    row.update(status=attempt["status"], model=attempt["model"], washed_at=attempt["washed_at"],
               label_source="vlm_pseudo", prompt_version=spec.WASH_VERSION,
               error=attempt.get("error", ""))
    if row["status"] != "ok":
        return row
    raw = attempt["parsed"]
    d, issues = spec.from_wash(raw)
    row.update({k: raw.get(k, "") for k in spec.WASH_FIELDS})
    row.update(scene=d["scene"], scene_disagree=int("conflict:scene_error" in issues),
               missing_fields=";".join(k for k in spec.WASH_FIELDS if k not in raw))
    if issues:
        row.update(status="invalid", error=";".join(issues))
    else:
        row.update(tri(d))
    return row


def load_attempts(work, contract, repair=False):
    """只修复中断造成的最后半行；已完成的历史记录保持不变。"""
    meta, path = ROOT / "manifest.json", ROOT / LEDGER
    if not meta.exists():
        if path.exists():
            raise ValueError("流水缺失版本信息，禁止混用")
        return {}
    if json.loads(meta.read_text()) != contract:
        raise ValueError("清单、模型或问卷与本轮 manifest 不符，禁止混洗")
    ids = {r["image_id"] for r in work}
    latest = {}
    if path.exists():
        with path.open("rb+" if repair else "rb") as f:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    if repair:
                        f.truncate(offset)
                    else:
                        print("检测到中断尾行，下次 --run 将恢复")
                    break
                a = json.loads(line)
                if (a["image_id"] not in ids or a["prompt_version"] != spec.WASH_VERSION
                        or a["model"] != contract["api"]["model"]):
                    raise ValueError("检测到其他批次记录")
                latest[a["image_id"]] = a
    return latest


def summary(work, attempts, publish=True):
    rows = [record(r, attempts[r["image_id"]]) for r in work if r["image_id"] in attempts]
    good = [r for r in rows if r["status"] == "ok"]
    bad = [r for r in rows if r["status"] != "ok"]
    statuses = Counter(r["status"] for r in rows)
    old_path = common.OUTPUTS / "wash_pseudo_gpt_rep.csv"
    old = {r["image_id"]: r for r in common.read_csv(old_path)
           if r["prompt_version"] == "wash_v4" and r["status"] == "ok"} if old_path.exists() else {}
    agreement = {}
    for k in ("pseudo_scene", "pseudo_depth"):
        pairs = [(str(r[k]), old[r["image_id"]][k]) for r in good if r["image_id"] in old]
        valid = [(a, b) for a, b in pairs if a in ("0", "1") and b in ("0", "1")]
        same = sum(a == b for a, b in valid)
        agreement[k] = dict(shared=len(pairs), comparable=len(valid), same=same,
                            rate=same / len(valid) if valid else None)
    issues = Counter(reason for r in bad if r["status"] == "invalid" for reason in r["error"].split(";"))
    report = dict(total=len(work), attempted=len(rows), pending=len(work)-len(rows), status=dict(statuses),
                  missing_or_placeholder={k: sum(not spec.valid_text(r.get(k)) for r in rows) for k in spec.OBS},
                  issues=dict(issues), comparison_v4=agreement,
                  scenes=dict(Counter(r["scene"] for r in good)),
                  beverages=dict(Counter(r["other_beverage_present"] for r in good if not r["is_screen"])),
                  screens=sum(r["is_screen"] for r in good))
    if publish:
        write_table(ROOT / CSV, rows, COLUMNS)
        write_table(ROOT / "review_v5.csv", bad, COLUMNS)
        write_json(ROOT / "quality_v5.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return report, good


def run(args, call, work, api, contract):
    common.load_env()
    key = os.getenv(api["api_key_env"], "").strip()
    if not key:
        raise SystemExit("缺少 " + api["api_key_env"] + "，请通过环境变量或仓库 .env 配置")
    latest = load_attempts(work, contract, repair=True)
    if not (ROOT / "manifest.json").exists():
        write_json(ROOT / "manifest.json", contract)
    todo = []
    for r in work:
        a = latest.get(r["image_id"])
        if a:
            status = record(r, a)["status"]
            if status == "ok" or (status == "invalid" and not args.retry_invalid):
                continue
        todo.append(r)
    if args.limit:
        todo = todo[:args.limit]
    print(f"本次待请求 {len(todo)} 张，教师模型 {api['model']}，已完成的有效标签不重复请求", flush=True)
    consecutive = 0
    try:
        with (ROOT / LEDGER).open("a", encoding="utf8") as ledger:
            for i, src in enumerate(todo, 1):
                try:
                    with Image.open(common.ROOT / src["canonical_path"]) as pic:
                        im = pic.convert("RGB")
                except (ValueError, OSError) as exc:
                    result = {"status": "img_error", "error": str(exc)}
                else:
                    result = call(api, im, key, prompt=spec.WASH_PROMPT)
                result.update(image_id=src["image_id"], model=api["model"], prompt_version=spec.WASH_VERSION,
                              washed_at=time.strftime("%Y-%m-%d %H:%M:%S"))
                if "error" in result:
                    result["error"] = result["error"].replace(key, "[redacted]")[:350]
                ledger.write(json.dumps(result, ensure_ascii=False) + "\n")
                ledger.flush()
                latest[src["image_id"]] = result
                row = record(src, result)
                status = row["status"]
                print(f"[{i}/{len(todo)}] {src['image_id']} {status} {row['error'][:160]}", flush=True)
                if i % 250 == 0:
                    summary(work, latest)
                consecutive = consecutive + 1 if status != "ok" else 0
                if result.get("http_status") in (400, 401, 402, 403, 404, 422) or consecutive >= 5:
                    print("接口配置错误或连续失败，暂停。请先检查日志，再用相同命令续跑。")
                    break
                if i < len(todo):
                    time.sleep(float(api.get("delay_seconds", 0)))
    finally:
        report, _ = summary(work, latest)
    return 0 if not report["pending"] and len(work) == report["status"].get("ok", 0) else 1


def main(call):
    ap = argparse.ArgumentParser(description="wash_v5 完整工作清单。默认只预检，不调用 API。")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true", help="校验清单、文件及断点")
    g.add_argument("--run", action="store_true", help="实际调用教师模型，自动跳过成功记录")
    g.add_argument("--check", action="store_true", help="从流水重算质量报告和 CSV，不调用 API")
    ap.add_argument("--limit", type=int, help="仅限制本次新增请求数，不改变样本池")
    ap.add_argument("--retry-invalid", action="store_true", help="额外重试格式或逻辑校验未通过的记录")
    args = ap.parse_args()
    if (args.limit is not None and args.limit <= 0) or ((args.limit or args.retry_invalid) and not args.run):
        ap.error("--limit 需要正整数，--limit 和 --retry-invalid 仅与 --run 共用")
    work, api, contract = inputs()
    if not args.run and not args.check:
        common.load_env()
        latest = load_attempts(work, contract)
        print("预检通过，未调用 API。", spec.WASH_VERSION, "图片", len(work), "已有记录", len(latest))
        print("模型", api["model"], "温度", api["temperature"], "凭据已配置", bool(os.getenv(api["api_key_env"])))
        print("分层", dict(Counter(r["stratum"] for r in work)), "输出", ROOT)
        return 0
    if args.check and not (ROOT / LEDGER).is_file():
        ap.error("没有 wash_v5 清洗流水，请先执行 --run")
    with locked():
        if args.check:
            report, good = summary(work, load_attempts(work, contract))
            return 0 if len(good) == len(work) else 1
        return run(args, call, work, api, contract)
