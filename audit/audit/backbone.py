"""模型 B 的冻结视觉 backbone：纯 torch DINOv2 ViT + safetensors 加载。

为什么不用 transformers：本机应用程序控制策略拦截 tokenizers / kernels._rust 原生 DLL，
transformers 5.x 加载模型链到 kernels 被拦、4.x 卡 tokenizers，均不可用。
safetensors 的 DLL 实测可用、torch 可用，故绕开 transformers 自建 ViT 读权重。

模块化契约：换 backbone（DINOv2 其它规格 / 服务器上的 CLIP）只改本模块 + config.prescreen，
prescreen / pipeline 不感知内部架构。子模块命名镜像 HF Dinov2Model 键名，
safetensors 权重可 load_state_dict 直灌。权重缺失 / 加载失败一律降级，绝不抛崩链路。
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .logutil import get_logger

log = get_logger(__name__)

# DINOv2 预处理器口径（dinov2-base/preprocessor_config.json）：ImageNet 归一化
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


# ---------------------------------------------------------------- 纯 torch ViT（命名镜像 HF）

class _PatchEmbeddings(nn.Module):
    def __init__(self, hidden: int, patch: int):
        super().__init__()
        self.projection = nn.Conv2d(3, hidden, kernel_size=patch, stride=patch)


class _Embeddings(nn.Module):
    def __init__(self, hidden: int, patch: int, image_size: int):
        super().__init__()
        self.patch_embeddings = _PatchEmbeddings(hidden, patch)
        n_patch = (image_size // patch) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden))
        self.position_embeddings = nn.Parameter(torch.zeros(1, n_patch + 1, hidden))
        self.mask_token = nn.Parameter(torch.zeros(1, hidden))
        self.patch = patch

    def interpolate_pos_encoding(self, h: int, w: int) -> torch.Tensor:
        """位置编码从原生网格双三次插值到当前输入网格（支持任意 patch 整数倍分辨率）。"""
        pos = self.position_embeddings
        cls_pos, patch_pos = pos[:, :1], pos[:, 1:]
        dim = patch_pos.shape[-1]
        sqrt_n = int(patch_pos.shape[1] ** 0.5)
        patch_pos = patch_pos.reshape(1, sqrt_n, sqrt_n, dim).permute(0, 3, 1, 2)
        hp, wp = h // self.patch, w // self.patch
        if (hp, wp) != (sqrt_n, sqrt_n):
            patch_pos = F.interpolate(patch_pos, size=(hp, wp), mode="bicubic", align_corners=False)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, -1, dim)
        return torch.cat([cls_pos, patch_pos], dim=1)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        b, _, h, w = pixel_values.shape
        x = self.patch_embeddings.projection(pixel_values).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, x], dim=1)
        return x + self.interpolate_pos_encoding(h, w)


class _SelfAttention(nn.Module):
    def __init__(self, hidden: int, heads: int):
        super().__init__()
        self.query = nn.Linear(hidden, hidden)
        self.key = nn.Linear(hidden, hidden)
        self.value = nn.Linear(hidden, hidden)
        self.heads = heads
        self.head_dim = hidden // heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q = self.query(x).reshape(b, n, self.heads, self.head_dim).transpose(1, 2)
        k = self.key(x).reshape(b, n, self.heads, self.head_dim).transpose(1, 2)
        v = self.value(x).reshape(b, n, self.heads, self.head_dim).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn = attn.softmax(dim=-1)
        return (attn @ v).transpose(1, 2).reshape(b, n, c)


class _Attention(nn.Module):
    def __init__(self, hidden: int, heads: int):
        super().__init__()
        self.attention = _SelfAttention(hidden, heads)
        self.output = nn.Module()
        self.output.dense = nn.Linear(hidden, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output.dense(self.attention(x))


class _LayerScale(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.lambda1 = nn.Parameter(torch.ones(hidden))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lambda1 * x


class _Mlp(nn.Module):
    def __init__(self, hidden: int, ratio: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden, hidden * ratio)
        self.fc2 = nn.Linear(hidden * ratio, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _Block(nn.Module):
    def __init__(self, hidden: int, heads: int, ratio: int, eps: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden, eps=eps)
        self.attention = _Attention(hidden, heads)
        self.layer_scale1 = _LayerScale(hidden)
        self.norm2 = nn.LayerNorm(hidden, eps=eps)
        self.mlp = _Mlp(hidden, ratio)
        self.layer_scale2 = _LayerScale(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.layer_scale1(self.attention(self.norm1(x)))
        x = x + self.layer_scale2(self.mlp(self.norm2(x)))
        return x


class _Encoder(nn.Module):
    def __init__(self, hidden: int, heads: int, ratio: int, layers: int, eps: float):
        super().__init__()
        self.layer = nn.ModuleList([_Block(hidden, heads, ratio, eps) for _ in range(layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.layer:
            x = blk(x)
        return x


class DINOv2ViT(nn.Module):
    """DINOv2 ViT（含 layerscale），输出 last_hidden_state，CLS 在 [:, 0]。"""

    def __init__(self, hidden=768, heads=12, layers=12, patch=14,
                 image_size=518, ratio=4, eps=1e-6):
        super().__init__()
        self.embeddings = _Embeddings(hidden, patch, image_size)
        self.encoder = _Encoder(hidden, heads, ratio, layers, eps)
        self.layernorm = nn.LayerNorm(hidden, eps=eps)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        x = self.embeddings(pixel_values)
        x = self.encoder(x)
        return self.layernorm(x)


# ---------------------------------------------------------------- 预处理

def preprocess(rgb: np.ndarray, resolution: int = 224) -> torch.Tensor:
    """DINOv2 预处理（输入 RGB uint8 HxWx3）：短边 resize 256（按分辨率等比）→ 中心裁 resolution → 归一化。"""
    h, w = rgb.shape[:2]
    shortest = int(round(resolution * 256 / 224))
    scale = shortest / min(h, w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_CUBIC)
    y0 = max(0, (nh - resolution) // 2)
    x0 = max(0, (nw - resolution) // 2)
    crop = rgb[y0:y0 + resolution, x0:x0 + resolution]
    if crop.shape[0] != resolution or crop.shape[1] != resolution:
        crop = cv2.resize(crop, (resolution, resolution), interpolation=cv2.INTER_CUBIC)
    arr = crop.astype(np.float32) / 255.0
    arr = (arr - _MEAN) / _STD
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()


# ---------------------------------------------------------------- 对外封装

class Backbone:
    """冻结 backbone 封装：加载权重、提取 CLS 特征；任何失败都降级而非抛崩。"""

    def __init__(self, model_path: str, resolution: int = 224, device: str = "cpu"):
        self.resolution = int(resolution)
        self.device = device
        self.available = False
        self.status = "uninitialized"
        self.dim = 0
        self._model = None
        try:
            cfg_path = os.path.join(model_path, "config.json")
            wt_path = os.path.join(model_path, "model.safetensors")
            if not (os.path.isfile(cfg_path) and os.path.isfile(wt_path)):
                self.status = f"missing_weights:{model_path}"
                log.warning("backbone 权重缺失，预筛降级: %s", self.status)
                return
            with open(cfg_path, encoding="utf-8") as f:
                mc = json.load(f)
            if mc.get("use_swiglu_ffn"):
                self.status = "unsupported_swiglu_ffn"
                log.warning("DINOv2 swiglu 变体未支持，预筛降级")
                return
            hidden = int(mc["hidden_size"])
            model = DINOv2ViT(
                hidden=hidden, heads=int(mc["num_attention_heads"]),
                layers=int(mc["num_hidden_layers"]), patch=int(mc["patch_size"]),
                image_size=int(mc["image_size"]), ratio=int(mc.get("mlp_ratio", 4)),
                eps=float(mc.get("layer_norm_eps", 1e-6)))
            from safetensors.torch import load_file
            sd = load_file(wt_path)
            model.load_state_dict(sd, strict=True)
            model.eval().requires_grad_(False).to(device)
            self._model = model
            self.dim = hidden
            self.available = True
            self.status = "ok"
            log.info("backbone 就绪: DINOv2 hidden=%d res=%d device=%s",
                     hidden, self.resolution, device)
        except Exception as e:  # noqa: BLE001 —— 降级而非崩溃
            self.status = f"error:{type(e).__name__}:{e}"
            log.warning("backbone 加载失败，预筛降级: %s", self.status)

    def extract(self, rgb: np.ndarray):
        """输入 RGB uint8 HxWx3。返回 (CLS 特征 np.float32[dim], status)。不可用时返回零向量 + 降级状态。"""
        if not self.available:
            return np.zeros(self.dim or 768, np.float32), self.status
        try:
            x = preprocess(rgb, self.resolution).to(self.device)
            with torch.no_grad():
                out = self._model(x)
            vec = out[0, 0].float().cpu().numpy()
            return vec, "ok"
        except Exception as e:  # noqa: BLE001
            log.warning("backbone 前向失败: %s", e)
            return np.zeros(self.dim, np.float32), f"error:{type(e).__name__}:{e}"