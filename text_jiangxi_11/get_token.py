"""销客 corpAccessToken 探活：打印 token 接口的原始响应。

凭证从仓库根 .env 读取（见 download_photos.py），本脚本不再保存任何明文密钥。
用法（在 text_jiangxi_11 目录下）：python get_token.py
"""
import json

import requests

from download_photos import APP_ID, APP_SECRET, APPCODE, HEADER_APP_ID, PERMANENT_CODE, TOKEN_URL

response = requests.post(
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
print(response.text)
