"""统一问卷与旧版他牌专项问卷，共用 VLM 传输和严格 JSON 解析。"""
import json
from pathlib import Path

from .vlm import VLMClient


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("重复字段")
        result[key] = value
    return result


class _StrictClient(VLMClient):
    @staticmethod
    def _parse(text):
        # 只接受单个完整对象，防止从截断内容、多个答案中误取 no。
        try:
            result = json.loads(text, object_pairs_hook=_unique_fields)
            if isinstance(result, dict):
                return result
        except ValueError:
            pass
        return {"parse_error": True}


    @staticmethod
    def _drink_fields(d, obs_key):
        keys = ("other_beverage_present", "other_beverage_type", "other_beverage_position", obs_key)
        if d.get("parse_error") or not all(isinstance(d.get(k), str) for k in keys):
            return {"parse_error": True, "other_beverage_present": "unknown"}
        out = {k: d[k].strip() for k in keys}
        out["evidence"] = out.pop(obs_key)
        state = out["other_beverage_present"].lower()
        if state not in ("yes", "no", "unknown") or not out["evidence"]:
            out["parse_error"] = True
            state = "unknown"
        if state == "no" and (out["other_beverage_type"] or out["other_beverage_position"]):
            out["warning"] = "否定结论与饮料类型或位置冲突"
            state = "unknown"
        out["other_beverage_present"] = state
        return out


class UnifiedVLMClient(_StrictClient):
    """V2，一次推理。首轮视觉字段沿用 VLMClient 的归一和补偿开关。"""

    def __init__(self, vlm_cfg):
        path = Path(__file__).with_name("prompt_unified.json")
        super().__init__({**vlm_cfg, "prompt_path": str(path)})

    @classmethod
    def beverage_result(cls, vlm):
        """仅取同次响应。新字段缺失时保留视觉结果，不触发第二次推理。"""
        out = cls._drink_fields(vlm, "other_beverage_obs")
        if out.pop("parse_error", False) or out["evidence"].lower() == "unknown":
            out.update(status="invalid", other_beverage_present="unknown",
                       error="统一问卷的其他饮料字段缺失或格式异常")
        else:
            out["status"] = "ok"
        return out


class BeverageClient(_StrictClient):
    """V1，仅在 dual 模式下对候选图片独立提问。"""

    def __init__(self, vlm_cfg, overrides):
        cfg = {**vlm_cfg, **overrides}
        cfg["prompt_path"] = overrides.get("prompt_path") or str(
            Path(__file__).with_name("prompt_beverage.json"))
        cfg["compensations"] = []
        super().__init__(cfg)

    @classmethod
    def _normalize(cls, d, compensations=None):
        return cls._drink_fields(d, "evidence")
