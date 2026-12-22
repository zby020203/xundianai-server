"""稽查名单仅供人工核实，不直接判罚。视觉标签和稽查结论独立。"""

RULE_VERSION = "scene_audit_v1"


def decide(vlm, hits, beverage=None):
    """第一次调用筛候选，只有 candidate 需要专项复核；第二次传入专项结果。"""
    scene = vlm.get("scene")
    abnormal = hits["scene_error"][0]
    shallow = hits["depth"][0]
    candidate = False

    def result(decision, reason):
        return {"version": RULE_VERSION, "decision": decision, "reason": reason,
                "candidate": candidate, "suspected": decision == "suspected",
                "scene_error": abnormal, "depth_insufficient": shallow,
                "scene_other": scene == "other"}

    status = vlm.get("status")
    if status == "prescreen_filtered":
        return result("filtered", "预筛拦下，未执行首轮识别")
    if status == "skipped":
        return result("review", "首轮识别未启用")
    if status != "ok":
        return result("failed", f"首轮识别失败（{status}）")
    if vlm.get("is_screen") or scene == "screen":
        return result("excluded", "拍屏，场景规则不适用")
    if not vlm.get("scene_known"):
        return result("review", "场景无法判断")
    if not abnormal:
        return result("excluded", "场景在陈列白名单内")
    if not shallow and scene != "other":
        if vlm.get("depth") != "yes":
            return result("review", "场景异常，非 other，纵深无法判断")
        return result("excluded", "场景异常，非 other 且纵深足够")

    candidate = True
    why = "、".join(k for k, ok in (("纵深不足", shallow), ("场景为 other", scene == "other")) if ok)
    if beverage is None:
        return result("candidate", f"场景异常，{why}，待核查他牌饮料")
    if beverage.get("status") != "ok":
        return result("failed", f"他牌饮料复核失败（{beverage.get('status')}）")
    state = beverage.get("other_beverage_present")
    if state == "yes":
        return result("excluded", "画面中可见他牌饮料")
    if state != "no":
        return result("review", "无法确认画面中是否有他牌饮料")
    return result("suspected", f"场景异常，{why}，未见他牌饮料，疑似摆拍待稽查")
