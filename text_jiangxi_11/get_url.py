"""销客 getPresignedUrl 探活：对一张照片换取预签名下载链接，打印原始响应。

凭证从仓库根 .env 读取（见 download_photos.py），本脚本不再保存任何明文密钥。
用法（在 text_jiangxi_11 目录下）：python get_url.py [照片ID(path)]
"""
import json
import sys

import requests

from download_photos import CORP_ID, OPEN_USER_ID, PRESIGNED_URL, TokenManager

path = sys.argv[1] if len(sys.argv) > 1 else "N_202611_11_50b89ddf9dcf4bfd9c530305712b8809"
response = requests.post(
    PRESIGNED_URL,
    headers={"Content-Type": "application/json"},
    data=json.dumps({
        "corpAccessToken": TokenManager().get(),
        "corpId": CORP_ID,
        "currentOpenUserId": OPEN_USER_ID,
        "data": {"paths": [path], "expire": 1000},
    }),
    timeout=60,
)
print(response.text)
