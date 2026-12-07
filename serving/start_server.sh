#!/usr/bin/env bash
# 后台启动 Qwen3.5-4B OpenAI 兼容服务（替代 ollama）。
# 日志：serving/server.log   停止：kill $(cat serving/server.pid)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=/home/yqsl/miniconda3/envs/xundian/bin/python

if [[ -f "$HERE/server.pid" ]] && kill -0 "$(cat "$HERE/server.pid")" 2>/dev/null; then
    echo "服务已在运行（pid=$(cat "$HERE/server.pid")），如需重启请先 kill"
    exit 0
fi

# 每次启动清空旧日志，避免排障时 grep 到上一轮的旧报错
nohup "$PY" "$HERE/serve_qwen35.py" "$@" > "$HERE/server.log" 2>&1 &
echo $! > "$HERE/server.pid"
echo "已启动 pid=$(cat "$HERE/server.pid")，日志：$HERE/server.log"
echo "模型加载约需 1~3 分钟，探活：curl http://127.0.0.1:8000/v1/models"