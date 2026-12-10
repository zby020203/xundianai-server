"""Qwen3.5-4B 本地 OpenAI 兼容推理服务（替代原 ollama qwen3-vl:2b）。

为什么自建而不用 vLLM：本机显卡 Quadro RTX 4000 仅 8GB 显存（Turing，不支持 BF16），
Qwen3.5-4B FP16 权重约 8.8GB 放不下整卡，vLLM 也不支持 Turing 上的 qwen3_5 混合线性注意力。
这里用 transformers + accelerate device_map 把权重按显存预算摊到 GPU+CPU，
对外暴露与 ollama/vLLM 相同的 /v1/chat/completions 协议，audit 链路只改 base_url 即可接入。

协议契约（与 audit/audit/vlm.py 的 openai 传输对齐）：
- GET  /v1/models            探活 + 模型列表（pipeline.available() 用）
- POST /v1/chat/completions  接受 messages 内 text + image_url(base64 data URI)
- 响应 choices[0].message.content / finish_reason + usage.*，空输出不会出现
  （enable_thinking=False 在 chat template 层关闭思考，预算全部留给 content）
- response_format=json_object 接受但不做约束解码：PROMPT 本身要求只输出 JSON，
  客户端 _parse 有 ```json 剥壳与正则兜底。

用法：
    python serving/serve_qwen35.py                      # 默认 127.0.0.1:8000（FP16+CPU offload）
    python serving/serve_qwen35.py --load-4bit          # NF4 动态 4bit 整卡（提速约一个数量级）
    python serving/serve_qwen35.py --port 8000 --gpu-mem 6.5GiB --cpu-mem 22GiB
    bash serving/start_server.sh                        # 后台启动 + 日志落盘（参数透传）
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO

# 内网连不上 huggingface.co，transformers 默认会拉 kernels-community 远程算子，
# 信任校验/离线缓存两头都过不去；USE_HUB_KERNELS=0 + use_kernels=False 全部走原生 torch。
os.environ.setdefault("USE_HUB_KERNELS", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

DEFAULT_MODEL = "/home/yqsl/桌面/zby/model/Qwen3.5-4B"
MODEL_ID = "Qwen3.5-4B"

_MODEL = None
_PROCESSOR = None
_DEVICE = None
_LOCK = threading.Lock()  # 单卡串行推理，避免并发请求挤爆显存
_ARGS = None


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_model(args) -> None:
    global _MODEL, _PROCESSOR, _DEVICE
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    log(f"加载模型：{args.model_path}")
    t = time.time()
    _PROCESSOR = AutoProcessor.from_pretrained(args.model_path)
    kwargs = dict(
        dtype=torch.float16,
        device_map="auto",
        max_memory={0: args.gpu_mem, "cpu": args.cpu_mem},
        use_kernels=False,
    )
    if args.load_4bit:
        # NF4 动态量化：权重整卡放下，免 CPU offload 往返；视觉塔保 FP16
        # （4bit 路径同样认 llm_int8_skip_modules，quantizer_bnb_4bit 源码已核）
        # lm_head 必须显式跳过：传了自定义 skip 列表后 transformers 不再加默认排除
        # （get_modules_to_not_convert 语义），而本模型 tie_word_embeddings=True，
        # lm_head 被量化后会被 tying 覆写为 FP16 embedding → generate 时 bnb assert 崩
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["visual", "lm_head"],
        )
        log("mode=NF4 4bit 动态量化（视觉塔 FP16）gpu=" + args.gpu_mem)
    else:
        log(f"dtype=float16（Turing 不支持 BF16）device_map=auto gpu={args.gpu_mem} cpu={args.cpu_mem}")
    _MODEL = Qwen3_5ForConditionalGeneration.from_pretrained(args.model_path, **kwargs)
    _MODEL.eval()
    _DEVICE = next(_MODEL.parameters()).device
    # 首个设备可能是 meta 之外的任意层，取输入 embedding 所在设备作为 inputs 目标
    _DEVICE = _MODEL.get_input_embeddings().weight.device
    log(f"模型就绪（{time.time() - t:.1f}s），输入设备={_DEVICE}")


def _parse_messages(messages: list):
    """OpenAI messages -> (chat_template 用 messages, PIL 图片列表)。只支持 base64 图片。"""
    from PIL import Image

    out_msgs, images = [], []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content")
        if isinstance(content, str):
            out_msgs.append({"role": role, "content": [{"type": "text", "text": content}]})
            continue
        parts = []
        for item in content or []:
            t = item.get("type")
            if t == "text":
                parts.append({"type": "text", "text": item.get("text", "")})
            elif t == "image_url":
                url = (item.get("image_url") or {}).get("url", "")
                b64 = re.sub(r"^data:image/[^;]+;base64,", "", url)
                im = Image.open(BytesIO(base64.b64decode(b64))).convert("RGB")
                images.append(im)
                parts.append({"type": "image"})
            else:
                raise ValueError(f"不支持的 content 类型: {t}")
        out_msgs.append({"role": role, "content": parts})
    return out_msgs, images


def chat_completions(req: dict) -> dict:
    import torch

    messages, images = _parse_messages(req.get("messages") or [])
    if not messages:
        raise ValueError("messages 为空")
    max_tokens = int(req.get("max_tokens") or req.get("max_completion_tokens") or 1500)
    temperature = float(req.get("temperature", 0.1))

    text = _PROCESSOR.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=bool(_ARGS.enable_thinking),
    )
    inputs = _PROCESSOR(text=[text], images=images or None, return_tensors="pt")
    inputs = {k: v.to(_DEVICE) for k, v in inputs.items()}
    prompt_len = int(inputs["input_ids"].shape[1])

    gen_kwargs = dict(
        max_new_tokens=max_tokens,
        do_sample=temperature > 0,
        pad_token_id=_PROCESSOR.tokenizer.pad_token_id or _PROCESSOR.tokenizer.eos_token_id,
    )
    if temperature > 0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = float(req.get("top_p", 0.9))

    t = time.time()
    with _LOCK, torch.no_grad():
        out = _MODEL.generate(**inputs, **gen_kwargs)
    new_tokens = out[0][prompt_len:]
    content = _PROCESSOR.tokenizer.decode(new_tokens, skip_special_tokens=True)
    n_new = int(new_tokens.shape[0])
    finish = "length" if n_new >= max_tokens else "stop"
    log(f"推理 {time.time() - t:.1f}s prompt_tokens={prompt_len} completion_tokens={n_new} "
        f"finish={finish} content_len={len(content)}")
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.get("model") or MODEL_ID,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                     "finish_reason": finish}],
        "usage": {"prompt_tokens": prompt_len, "completion_tokens": n_new,
                  "total_tokens": prompt_len + n_new},
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):  # 静默默认访问日志，用自己的 log()
        pass

    def _send(self, code: int, obj: dict) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/")
        if path in ("/v1/models", "/models"):
            self._send(200, {"object": "list", "data": [
                {"id": MODEL_ID, "object": "model", "created": int(time.time()),
                 "owned_by": "local"}]})
        elif path in ("/health", ""):
            self._send(200, {"status": "ok", "model": MODEL_ID})
        else:
            self._send(404, {"error": {"message": f"未知路径 {self.path}"}})

    def do_POST(self):
        path = self.path.split("?")[0].rstrip("/")
        if path not in ("/v1/chat/completions", "/chat/completions"):
            self._send(404, {"error": {"message": f"未知路径 {self.path}"}})
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n) or b"{}")
            if req.get("stream"):
                self._send(501, {"error": {"message": "本服务不支持 stream"}})
                return
            self._send(200, chat_completions(req))
        except Exception as e:
            log(f"请求失败：{e}\n{traceback.format_exc()}")
            self._send(500, {"error": {"message": str(e), "type": type(e).__name__}})


def main() -> int:
    global _ARGS
    ap = argparse.ArgumentParser(description="Qwen3.5-4B OpenAI 兼容服务")
    ap.add_argument("--model-path", default=os.environ.get("QWEN35_MODEL_PATH", DEFAULT_MODEL))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--gpu-mem", default="6.5GiB", help="GPU 显存预算（8GB 卡留余量给激活）")
    ap.add_argument("--cpu-mem", default="22GiB", help="CPU 内存预算（放不下的层 offload）")
    ap.add_argument("--enable-thinking", action="store_true",
                    help="默认关闭思考；开启会挤占 content 预算，仅调试用")
    ap.add_argument("--load-4bit", action="store_true",
                    help="NF4 动态 4bit 加载（整卡放下、免 offload 提速）；视觉塔保 FP16；"
                         "缺省 FP16+CPU offload 旧口径")
    _ARGS = ap.parse_args()

    load_model(_ARGS)
    srv = ThreadingHTTPServer((_ARGS.host, _ARGS.port), Handler)
    log(f"服务已启动：http://{_ARGS.host}:{_ARGS.port}/v1 （model={MODEL_ID}）")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        log("收到中断，退出")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())