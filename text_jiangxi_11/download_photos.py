"""
批量下载《江西11月常温货架照片ID.xlsx》中的照片到 photo/ 目录。

流程：
  1. 调 corpAccessToken/get/V2 获取 corpAccessToken（约 1 小时有效，自动续期）
  2. 按批次调 crm/v2/file/getPresignedUrl 换取预签名下载链接（约 16 分钟有效）
  3. 拿到链接后立即并发下载，因此链接短有效期不影响使用

文件命名：以 照片ID(path).jpg 命名（全局唯一），原始文件名等元数据记录到 photo/manifest.csv，
后续做识别时可直接读 manifest.csv 做映射。

凭证：密钥（FXIAOKE_APP_SECRET / FXIAOKE_PERMANENT_CODE / FXIAOKE_APPCODE）只从仓库根 .env
读取（.env 已 gitignore；模板见 .env.example），代码里不留明文。企业标识符不是密钥，留在本文件。

用法（在 text_jiangxi_11 目录下）：
  python download_photos.py                 # 下载全部
  python download_photos.py --limit 50      # 先试跑 50 张
  python download_photos.py --workers 8     # 调整并发数
中断后直接重跑即可，已下载的文件会自动跳过。
"""

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import openpyxl
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
XLSX_PATH = os.path.join(BASE_DIR, "江西11月常温货架照片ID.xlsx")
PHOTO_DIR = os.path.join(BASE_DIR, "photo")
MANIFEST_PATH = os.path.join(PHOTO_DIR, "manifest.csv")
FAILED_PATH = os.path.join(PHOTO_DIR, "failed.csv")

# 企业标识符（不是密钥）
APP_ID = "FSAID_131a6cc"
HEADER_APP_ID = "FSAID_131a65f"
CORP_ID = "FSCID_A5400BB4B4DA0797423AEABF0130FC36"
OPEN_USER_ID = "FSUID_518FB12373988A9BD7712AF97FC0B662"


def _load_secrets() -> tuple:
    """密钥只从仓库根 .env 读（复用 Data_Cleaning/common.load_env，真实环境变量优先），缺失直接退出。"""
    sys.path.insert(0, os.path.join(BASE_DIR, "..", "Data_Cleaning"))
    from common import load_env  # noqa: E402  标准库依赖，按路径加载避免包名冲突

    load_env()
    keys = ("FXIAOKE_APP_SECRET", "FXIAOKE_PERMANENT_CODE", "FXIAOKE_APPCODE")
    missing = [k for k in keys if not os.environ.get(k)]
    if missing:
        sys.exit(f"缺少销客凭证环境变量 {missing}：复制 .env.example 为仓库根 .env 并填写")
    return tuple(os.environ[k] for k in keys)


APP_SECRET, PERMANENT_CODE, APPCODE = _load_secrets()

TOKEN_URL = "https://open.fxiaoke.com/cgi/corpAccessToken/get/V2"
PRESIGNED_URL = "https://open.fxiaoke.com/cgi/crm/v2/file/getPresignedUrl"

BATCH_SIZE = 50          # 每次换链接的照片数
TOKEN_REFRESH_SEC = 3000  # 提前于 1 小时过期前刷新 token
MAX_RETRIES = 3


class TokenManager:
    """获取并缓存 corpAccessToken，过期前自动刷新。"""

    def __init__(self):
        self._token = None
        self._obtained_at = 0.0

    def get(self, force=False):
        if force or self._token is None or time.time() - self._obtained_at > TOKEN_REFRESH_SEC:
            resp = requests.post(
                TOKEN_URL,
                headers={
                    "Authorization": f"APPCODE {APPCODE}",
                    "appId": HEADER_APP_ID,
                    "Content-Type": "application/json",
                },
                data=json.dumps({
                    "appId": APP_ID,
                    "appSecret": APP_SECRET,
                    "permanentCode": PERMANENT_CODE,
                }),
                timeout=30,
            )
            body = resp.json()
            if body.get("errorCode") != 0:
                raise RuntimeError(f"获取 token 失败: {body}")
            self._token = body["corpAccessToken"]
            self._obtained_at = time.time()
            print(f"[token] 已刷新，有效期 {body.get('expiresIn')} 秒")
        return self._token


def load_manifest_rows():
    """读取 xlsx，返回去重后的照片元数据列表。"""
    wb = openpyxl.load_workbook(XLSX_PATH, read_only=True)
    ws = wb.worksheets[0]
    rows = list(ws.iter_rows(values_only=True))
    header = [str(h) for h in rows[0]]
    idx = {name: i for i, name in enumerate(header)}

    photos = {}
    for row in rows[1:]:
        path = row[idx["照片ID(path)"]]
        if not path:
            continue
        path = str(path).strip()
        if path in photos:
            continue
        photos[path] = {
            "path": path,
            "filename": row[idx["文件名"]] or "",
            "ext": (row[idx["扩展名"]] or "jpg").lower().lstrip("."),
            "record_id": row[idx["记录id"]] or "",
            "photo_no": row[idx["照片序号"]] or "",
            "label": row[idx["label"]] or "",
            "creator": row[idx["创建人"]] or "",
            "dept": row[idx["销售组(直属部门)"]] or "",
        }
    return list(photos.values())


def get_presigned(token_mgr, paths):
    """批量换取预签名下载链接，返回 {path: url}。token 失效时刷新一次重试。"""
    for attempt in range(2):
        resp = requests.post(
            PRESIGNED_URL,
            headers={"Content-Type": "application/json"},
            data=json.dumps({
                "corpAccessToken": token_mgr.get(force=(attempt > 0)),
                "corpId": CORP_ID,
                "currentOpenUserId": OPEN_USER_ID,
                "data": {"paths": paths, "expire": 1000},
            }),
            timeout=60,
        )
        body = resp.json()
        if body.get("errorCode") == 0:
            return {item["path"]: item["url"] for item in body.get("data", [])}
        print(f"[warn] 换链接失败(第{attempt + 1}次): errorCode={body.get('errorCode')} {body.get('errorMessage')}")
        time.sleep(2)
    return {}


def download_one(session, photo, url, max_retries=MAX_RETRIES):
    """下载单张图片到 photo/{path}.{ext}，失败返回错误信息。"""
    out_path = os.path.join(PHOTO_DIR, f"{photo['path']}.{photo['ext']}")
    for attempt in range(max_retries):
        try:
            with session.get(url, stream=True, timeout=120) as resp:
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code}")
                tmp_path = out_path + ".part"
                with open(tmp_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1 << 16):
                        if chunk:
                            f.write(chunk)
                os.replace(tmp_path, out_path)
            return photo["path"], None
        except Exception as e:  # noqa: BLE001
            if attempt < max_retries - 1:
                time.sleep(1 + attempt * 2)
            err = str(e)
    return photo["path"], err


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="只下载前 N 张（用于试跑）")
    parser.add_argument("--workers", type=int, default=8, help="并发下载线程数")
    args = parser.parse_args()

    os.makedirs(PHOTO_DIR, exist_ok=True)
    photos = load_manifest_rows()
    if args.limit:
        photos = photos[: args.limit]

    todo = [p for p in photos if not os.path.exists(os.path.join(PHOTO_DIR, f"{p['path']}.{p['ext']}"))]
    print(f"总计 {len(photos)} 张，已完成 {len(photos) - len(todo)} 张，待下载 {len(todo)} 张")

    if not todo:
        return

    # 写清单（追加模式，保留历史记录）
    manifest_exists = os.path.exists(MANIFEST_PATH)
    recorded = set()
    if manifest_exists:
        with open(MANIFEST_PATH, newline="", encoding="utf-8-sig") as f:
            recorded = {row["path"] for row in csv.DictReader(f)}
    with open(MANIFEST_PATH, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(photos[0].keys()) + ["local_file", "status"])
        if not manifest_exists:
            writer.writeheader()
        for p in photos:
            if p["path"] not in recorded:
                writer.writerow({**p, "local_file": f"{p['path']}.{p['ext']}", "status": "pending"})

    token_mgr = TokenManager()
    session = requests.Session()
    ok_count = fail_count = 0
    failed = []
    start = time.time()

    for i in range(0, len(todo), BATCH_SIZE):
        batch = todo[i: i + BATCH_SIZE]
        urls = get_presigned(token_mgr, [p["path"] for p in batch])

        for p in batch:
            if p["path"] not in urls:
                failed.append((p["path"], "no_url"))
                fail_count += 1

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(download_one, session, p, urls[p["path"]]): p
                        for p in batch if p["path"] in urls}
            for fut in as_completed(futures):
                path, err = fut.result()
                if err:
                    failed.append((path, err))
                    fail_count += 1
                else:
                    ok_count += 1

        elapsed = time.time() - start
        done = ok_count + fail_count
        speed = done / elapsed if elapsed > 0 else 0
        remain = (len(todo) - done) / speed if speed > 0 else 0
        print(f"[进度] {done}/{len(todo)}  成功 {ok_count}  失败 {fail_count}  "
              f"{speed:.1f} 张/秒  预计剩余 {remain / 60:.1f} 分钟")

        if fail_count and any(e == "no_url" for _, e in failed[-len(batch):]):
            time.sleep(3)  # 换链接失败时稍作等待，避免连续打接口

    # 记录失败清单，方便针对性重跑
    if failed:
        with open(FAILED_PATH, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["path", "error"])
            writer.writerows(failed)
        print(f"完成：成功 {ok_count}，失败 {fail_count}，失败清单见 {FAILED_PATH}")
    else:
        if os.path.exists(FAILED_PATH):
            os.remove(FAILED_PATH)
        print(f"全部完成：成功 {ok_count} 张，耗时 {(time.time() - start) / 60:.1f} 分钟")


if __name__ == "__main__":
    sys.exit(main())
