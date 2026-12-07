"""模型 B：高召回预筛分类器 = 冻结 backbone + 每类一个 sigmoid 分类头。

架构共识（grill）：链路只保留两个模型——B 预筛 + A 精判 VLM。B 插在质量之后、检索之前，
使命是把海量图压到少量可疑图再进 VLM（导师吞吐约束）。backbone 冻结，加类别只训新头、
不动旧头（零遗忘）；头权重就绪后原位替换，本模块与 pipeline 不改。

原型期契约：分类头尚未训练（伪标签未洗）时，B 加载 backbone 产出特征但**不做过滤、全部放行**，
status=head_untrained 并入 degraded 显式声明，完整链路靠本地 VLM 跑通。绝不静默假装已筛。

模块化：换 backbone 改 backbone.py + config；换/加分类头只改 head_path 权重文件 + categories。
"""
from __future__ import annotations

import os

import numpy as np

from .backbone import Backbone
from .logutil import get_logger

log = get_logger(__name__)


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


class Prescreen:
    """预筛器。predict 返回 pass_through（是否放行进 VLM）+ 各类概率 + 降级状态。"""

    def __init__(self, cfg: dict):
        self.enabled = bool(cfg.get("enabled", True))
        self.categories = list(cfg.get("categories", ["scene_error"]))
        self.threshold = float(cfg.get("threshold", 0.5))
        self.backbone = None
        self.heads: dict = {}
        self.heads_status = "head_untrained"
        if not self.enabled:
            self.status = "disabled"
            return
        model_path = cfg.get("model_path", "")
        self.backbone = Backbone(model_path, int(cfg.get("resolution", 224)),
                                 cfg.get("device", "cpu"))
        self.status = "ok" if self.backbone.available else self.backbone.status
        self._load_heads(cfg.get("head_path", ""))

    def _load_heads(self, head_path: str):
        """头权重 .npz：每类 <category>_weight[dim] + <category>_bias 标量。空/缺失=未训练。"""
        if not head_path or not os.path.isfile(head_path):
            self.heads_status = "head_untrained"
            log.info("预筛分类头未训练（head_path 空或缺失），原型期全部放行")
            return
        try:
            data = np.load(head_path)
            for cat in self.categories:
                wk, bk = f"{cat}_weight", f"{cat}_bias"
                if wk in data:
                    w = np.asarray(data[wk], np.float32).reshape(-1)
                    b = float(np.asarray(data[bk]).reshape(-1)[0]) if bk in data else 0.0
                    self.heads[cat] = (w, b)
            self.heads_status = "ok" if self.heads else "head_untrained"
            log.info("预筛分类头就绪: %s", sorted(self.heads))
        except Exception as e:  # noqa: BLE001
            self.heads_status = f"error:{type(e).__name__}:{e}"
            log.warning("预筛分类头加载失败，按未训练直通: %s", self.heads_status)

    def predict(self, rgb: np.ndarray) -> dict:
        if not self.enabled:
            return {"status": "disabled", "pass_through": True, "scores": {}}
        if self.backbone is None or not self.backbone.available:
            st = self.backbone.status if self.backbone else "unavailable"
            return {"status": "unavailable", "pass_through": True, "scores": {},
                    "degraded": f"prescreen:{st}"}
        vec, bstatus = self.backbone.extract(rgb)
        if bstatus != "ok":
            return {"status": "unavailable", "pass_through": True, "scores": {},
                    "degraded": f"prescreen:{bstatus}"}
        if not self.heads:
            # 原型期：头未训练 → 不过滤、全放行，显式降级声明
            return {"status": "head_untrained", "pass_through": True, "scores": {},
                    "feature_dim": int(vec.shape[0]), "degraded": "prescreen:head_untrained"}
        scores = {}
        for cat, (w, b) in self.heads.items():
            if w.shape[0] == vec.shape[0]:
                scores[cat] = round(_sigmoid(float(vec @ w) + b), 4)
        # 召回优先：任一启用类别达阈值即放行（宁可多放不可漏）
        pass_through = any(scores.get(c, 0.0) >= self.threshold for c in self.categories)
        return {"status": "ok", "pass_through": bool(pass_through), "scores": scores,
                "threshold": self.threshold, "feature_dim": int(vec.shape[0])}