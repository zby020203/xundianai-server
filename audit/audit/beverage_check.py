"""他牌饮料专项问卷。只复用现有推理服务和传输协议。"""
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


class BeverageClient(VLMClient):
    def __init__(self, vlm_cfg, overrides):
        cfg = {**vlm_cfg, **overrides}
        cfg["prompt_path"] = overrides.get("prompt_path") or str(
            Path(__file__).with_name("prompt_beverage.json"))
        cfg["compensations"] = []
        super().__init__(cfg)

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
    def _normalize(d, compensations=None):
        keys = ("other_beverage_present", "other_beverage_type",
                "other_beverage_position", "evidence")
        if d.get("parse_error") or not all(isinstance(d.get(k), str) for k in keys):
            return {"parse_error": True, "other_beverage_present": "unknown"}
        out = {k: d[k].strip() for k in keys}
        state = out["other_beverage_present"].lower()
        if state not in ("yes", "no", "unknown") or not out["evidence"]:
            out["parse_error"] = True
            state = "unknown"
        if state == "no" and (out["other_beverage_type"] or out["other_beverage_position"]):
            # 否定结论与品类或位置相矛盾，交给人工。
            state = "unknown"
        out["other_beverage_present"] = state
        return out
