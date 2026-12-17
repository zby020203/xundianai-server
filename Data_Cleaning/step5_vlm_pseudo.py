# -*- coding: utf-8 -*-
"""Data_Cleaning ⑤VLM 预标：云端强视觉模型（VL）对 canonical 图打五类伪标签。

定位
----
- 接在 step1~4 之后，是数据生产线的预标环节：消费 worklist + canonical 图，产出
  label_source=vlm_pseudo 的**训练伪标签**（喂模型 A 结构化字段 / 模型 B 每类二值头）。
- 产物落 Data_Cleaning/outputs/，统计追加进 run_summary.json（common.bump_summary）。
- 这是训练伪标签，不是评估真值；评估集仍须人工签认，严禁拿本脚本输出自评（循环评估）。

口径同源（关键）
----------------
复用 audit 识别链路的纯函数口径，保证洗出的标签与识别判定一致：
- vlm._b64 缩略图、VLMClient._parse 解析（标签直出，不再走 _normalize 补偿层）；
- 场景白名单交叉核对复用 vlm.SCENE_WHITELIST（已知枚举集本地镜像），与识别口径同源。
audit 包 __init__ 轻量（无 torch），vlm/rules 仅依赖 requests/PIL/numpy，正常 import 即可。
洗数据 PROMPT(wash_v4) 为**标签直出**：强模型直接输出空瓶/纵深/场景三类摆拍标签 + is_screen，
无需 2B 的观察补偿层；场景另保留 scene 枚举做白名单交叉核对（QA 旗标）。

三态伪标签
----------
每类 positive(1) / negative(0) / unknown("")；unknown（遮挡/不可判/拍屏不适用）**排除出
训练**，绝不当负样本——不把“没查”洗成“没问题”。这是“按片启用字段”质量闸的数据基础。

用法
----
    # 先空跑：验证抽样与图片定位，不调 API、不花额度
    python step5_vlm_pseudo.py --dry-run
    # 填好 config.json 的 wash.api.model（必须视觉模型，如 qwen-vl-max），再配 key
    #   推荐：仓库根 .env 写 DASHSCOPE_API_KEY=sk-xxxx（common.load_env 自动读取，已 gitignore）
    #   或临时环境变量：  PowerShell:  $env:DASHSCOPE_API_KEY="sk-xxxx"
    python step5_vlm_pseudo.py
    python step5_vlm_pseudo.py --total 50 --model qwen-vl-max   # 覆盖参数
    python step5_vlm_pseudo.py --reasoning-effort high           # GPT 系思考强度（reasoning_effort），缺省=模型默认档
    python step5_vlm_pseudo.py --ids-file outputs/wash_rep_ids.txt  # 只洗名单（代表图，去重后每图一张）
    python step5_vlm_pseudo.py                                  # 重跑只跳过成功行，失败行自动重跑
    python step5_vlm_pseudo.py --keep-failed                     # 旧行为：已有行（含失败）全跳过

申请清单：阿里云账号+实名 → 开通百炼 → 创建 API-KEY → 选对**视觉**模型并确认其免费额度
→ 出域许可覆盖该服务商。文本旗舰（qwen-max 系）看不了图，不能用于洗数据。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import Counter

import requests
from PIL import Image

import common

# 正常 import audit 包（vlm.py 有相对导入，不能按文件路径加载）；__init__ 轻量无 torch。
sys.path.insert(0, str(common.AUDIT))
from audit import vlm                                 # noqa: E402
from audit.logutil import get_logger, setup_logging   # noqa: E402

log = get_logger("wash")

# 场景白名单与已知枚举集（与 audit/vlm.py 同源；vlm 重构后白名单常量移至 vlm）。
_SCENE_KNOWN = vlm.SCENE_WHITELIST | {
    "snack_shelf", "other_shelf", "counter", "table", "outdoor", "storage", "screen", "other"}

PROMPT_VERSION = "wash_v4"

# 洗数据提示词（标签直出）：强模型直接打摆拍三类标签，口径写进提示词；看不清填 unknown，禁止猜测。
# 空瓶≥1 即实锤（不设数量门槛）；纵深三态（遮挡=unknown）；场景白名单制；is_screen 作拍屏幕信号+摆拍护栏。
# wash_v3 只改纵深条款（单变量，便于 A/B 归因）：从"认品牌"降为"认包装视觉族"，并堵住
# "元气自家多 SKU 形态不同被误判他牌"与"元气他牌混放被当纵深不足"两个洞。
# 空瓶条款暂不动：业务表「空瓶」口径与导师定义是否同义尚未人工裁决，改了会污染对比归因。
# wash_v4 只改场景条款（单变量）：补齐与推理问卷(audit/audit/prompt_vlm.json)的两处口径——
# 冰柜顶/盖上摆瓶不算饮料冰柜（归 counter/table=场景错误）、割箱堆箱仅认割箱露出饮料的堆放。
WASH_PROMPT = """你是零售巡店图像审核员，直接给图片打摆拍问题标签。先看清证据再下结论，看不清的填 unknown，禁止猜测。
元气森林产品：气泡水、外星人电解质水、维C水、维B水、冰茶、好望水。
标签口径：
- empty_bottle（空瓶）：陈列面出现≥1支无液体透明空瓶即 true（1支也实锤），没有=false。密封透明瓶默认有液体，仅当液面线清晰可见(低于瓶肩)或瓶口敞开/瓶身压瘪才算空瓶。
- depth_insufficient（纵深不足）：只看前排元气瓶正后方那一列。不比品牌字样（低分辨率下认不准），比包装视觉族=瓶盖颜色+标签主色+瓶身轮廓。按顺序判：
  ① 后方是空层板/货架背板/冰柜内壁，或是非饮料形态（零食袋、礼盒、纸盒、日用品瓶、酒瓶、纸箱）→ true（摆拍最典型的样子，实锤）；
  ② 后方看得见是饮料瓶/罐，但视觉族明显不属于元气家族（红盖可乐、蓝标矿泉水、金棕色瓶、与前排完全不成套且铺满整层）→ true；
  ③ 后方能看出元气家族视觉族（白/黄/绿/紫/橙盖+浅色透明瓶身，或同款重复多排）→ false。元气自家不同SKU（气泡水细圆瓶/外星人方瓶运动盖/冰茶大瓶）形态不同但都算元气，不得仅因形态与前排不同就判true；
  ④ 后方被前排遮挡、只见缝隙或一片瓶身，无法确认上述任何一条 → "unknown"，禁止猜测。
  后方元气与他牌混放、只要确实还有元气产品 → false（定义是"有元气即合格"）。单排等距正对镜头往往是摆拍，整齐不是合格依据。
- scene_error（场景错误）：合法场景仅限 饮料货架/饮料冰柜(冰柜柜体内部,含他司)/割箱堆箱(纸箱割开露出饮料的堆放)/端架，其余(零食文具货架/收银台/餐区桌面/路边/仓库等)=true，合法=false。注意：冰柜顶部或柜盖上摆瓶不算饮料冰柜，归 counter/table，=true；未割箱的整箱堆垛不算割箱堆箱。
- is_screen（拍屏幕）：翻拍屏幕/显示器/电视=true（UI、状态栏、机身边框、摩尔纹、拼接缝），否则=false。

只输出 JSON：
{"empty_bottle":true/false,"depth_insufficient":true/false/"unknown","scene_error":true/false,"is_screen":true/false,"scene":"drink_shelf/drink_freezer/case_display/endcap/snack_shelf/other_shelf/counter/table/outdoor/storage/screen/other/unknown","evidence":"一句中文观察依据","confidence":0到1}"""

# 输出 CSV 列：溯源 + 模型直出标签/证据 + 三态伪标签（喂模型 B）+ 场景白名单核对旗标 + 状态。
CSV_FIELDS = [
    "image_id", "image_path", "canonical_path", "stratum",
    "empty_bottle", "depth_insufficient", "scene_error", "is_screen",
    "scene", "evidence", "confidence",
    "pseudo_scene", "pseudo_depth", "pseudo_empty", "pseudo_screen", "scene_disagree",
    "missing_fields", "label_source", "model", "prompt_version", "status", "error", "washed_at",
]


def sample_stratified(rows: list, alloc: dict, seed: int) -> list:
    """按 stratum 配额抽样；某层不足则全取，缺口不强行补到别层（保持分层语义）。"""
    rng = random.Random(seed)
    by = {}
    for r in rows:
        by.setdefault(r.get("stratum", "?"), []).append(r)
    picked = []
    for stratum, n in alloc.items():
        pool = by.get(stratum, [])
        if not pool:
            log.warning("[sample] stratum=%s 在 worklist 中不存在，跳过", stratum)
            continue
        take = min(int(n), len(pool))
        if take < int(n):
            log.warning("[sample] stratum=%s 配额 %s 但池仅 %s，全取", stratum, n, len(pool))
        picked.extend(rng.sample(pool, take))
    rng.shuffle(picked)
    return picked


def sample_random(rows: list, categories: list, total: int, seed: int) -> list:
    """随机抽样：从指定摆拍类别的候选图（cand_<cat>=1）里随机抽 total 张。

    用候选标志（多标签）而非优先级 stratum 筛选，保留共现样本；
    套拍/负样本/黑盒（三类 cand 全 0）自然被排除。随机即按池自然比例，不设类别配额。
    """
    cols = ["cand_" + c for c in categories]
    pool = [r for r in rows if any(str(r.get(c, "0")).strip() == "1" for c in cols)]
    rng = random.Random(seed)
    take = min(int(total), len(pool))
    if take < int(total):
        log.warning("[sample] 候选池仅 %s 张，不足配额 %s，全取", len(pool), total)
    picked = rng.sample(pool, take)
    log.info("[sample] 三类摆拍候选池=%s 张，随机抽 %s 张", len(pool), take)
    return picked


def _tri_bool(x):
    """三态布尔：1=true / 0=false / ""=缺失或不可解析（绝不当负例）。

    关键：模型漏输字段时 p.get(k) 为 None，必须归 unknown 而非 False，
    否则“模型没说”会被静默洗成“明确没问题”的假负例污染训练集。
    """
    if x is None:
        return ""
    s = str(x).strip().lower()
    if s in ("true", "1", "yes", "y", "是"):
        return 1
    if s in ("false", "0", "no", "n", "否"):
        return 0
    return ""


def derive_tri_state(p: dict) -> dict:
    """从模型直出标签推导每类三态伪标签（标签直出口径）。

    1=positive, 0=negative, ""=unknown/不适用/模型未说（排除出训练）。
    - 空瓶/纵深/场景/拍屏均走 _tri_bool：缺失或不可解析→""，绝不静默当负例。
    - 纵深 true→1 / false→0 / unknown→""（遮挡不判）。
    - 场景：模型直出 scene_error 为标签；另用 scene 枚举按白名单交叉核对，
      不一致置 scene_disagree=1 供人工优先复核（QA 旗标，不覆盖标签）。
    - 拍屏(is_screen 明确=1)时摆拍三类不适用，置 ""；is_screen 缺失时不假设它是拍屏。
    """
    screen = _tri_bool(p.get("is_screen"))
    out = {"screen": screen, "disagree": ""}
    if screen == 1:
        out["scene"] = out["depth"] = out["empty"] = ""
        return out
    out["empty"] = _tri_bool(p.get("empty_bottle"))
    out["depth"] = _tri_bool(p.get("depth_insufficient"))
    model_err = _tri_bool(p.get("scene_error"))
    out["scene"] = model_err
    scene = str(p.get("scene", "unknown")).strip().lower()
    if model_err != "" and scene in _SCENE_KNOWN:
        derived_err = scene not in vlm.SCENE_WHITELIST
        out["disagree"] = 1 if derived_err != (model_err == 1) else 0
    return out


def call_cloud(api: dict, im: Image.Image, api_key: str) -> dict:
    """OpenAI 兼容 /chat/completions 调用云端 VL，返回 {status, parsed/raw, error}。

    复用 vlm._b64 缩略图与 VLMClient._parse 解析，保证与识别链路同一套信封/解析口径。
    """
    b64 = vlm._b64(im, int(api.get("image_max_side", 1024)))
    endpoint = str(api["base_url"]).rstrip("/") + "/chat/completions"
    payload = {
        "model": api["model"],
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": WASH_PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ]}],
        "stream": False,
        "temperature": float(api.get("temperature", 0.1)),
        "max_tokens": int(api.get("max_tokens", 1500)),
    }
    # 思考开关：Qwen3 系混合思考模型可能默认开思考，把 token 预算耗在 reasoning 上
    # 导致 content 恒空（本地 qwen3-vl:2b 实测坑）。洗数据要直接 JSON，默认关思考。
    # 三态：false/true 下发 enable_thinking；null 省略该参数（模型不支持时用，避免 400）。
    # 注意：百炼兼容层开思考(true)通常要求 stream=true，本脚本非流式，故洗数据保持 false。
    et = api.get("enable_thinking", False)
    if et is not None:
        payload["enable_thinking"] = bool(et)
    # GPT 系思考强度（OpenAI reasoning_effort）：不传=模型默认档；推理 token 计入 max_tokens 预算。
    if api.get("reasoning_effort"):
        payload["reasoning_effort"] = api["reasoning_effort"]
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    retries = int(api.get("retries", 2))
    last_err = ""
    for attempt in range(retries + 1):
        try:
            r = requests.post(endpoint, json=payload, headers=headers,
                              timeout=int(api.get("timeout", 120)))
            if r.status_code != 200:
                last_err = f"HTTP {r.status_code}: {r.text[:300]}"
                log.error("[cloud] %s", last_err)
                if r.status_code in (429, 500, 502, 503) and attempt < retries:
                    time.sleep(2 * (attempt + 1))
                    continue
                return {"status": "error", "error": last_err}
            data = r.json()
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message", {}) or {}
            text = str(msg.get("content") or "")
            finish = choice.get("finish_reason")
            usage = data.get("usage", {}) or {}
            thinking = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
            if not text.strip():
                # 思考耗尽预算指纹：finish_reason=length + completion_tokens≈max_tokens + thinking 非空。
                err = (f"模型输出为空（finish_reason={finish} "
                       f"completion_tokens={usage.get('completion_tokens')} thinking_len={len(thinking)}）")
                if thinking and finish == "length":
                    err += "——疑似思考耗尽 token 预算，确认 wash.api.enable_thinking=false"
                log.error("[cloud] %s", err)
                return {"status": "empty_response", "error": err, "raw": ""}
            reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
            log.debug("[cloud] finish_reason=%s completion_tokens=%s reasoning_tokens=%s thinking_len=%s",
                      finish, usage.get("completion_tokens"), reasoning_tokens, len(thinking))
            parsed = vlm.VLMClient._parse(text)
            if parsed.get("parse_error"):
                return {"status": "parse_error", "error": "输出无法解析为 JSON", "raw": text[:300]}
            return {"status": "ok", "parsed": parsed, "raw": text[:300]}
        except Exception as e:
            last_err = str(e)
            log.error("[cloud] 调用异常（第 %s 次）：%s", attempt + 1, last_err)
            if attempt < retries:
                time.sleep(2 * (attempt + 1))
    return {"status": "error", "error": last_err}


def _is_ok(r: dict) -> bool:
    return str(r.get("status", "")).strip().lower() == "ok"


def _masked_argv() -> list:
    """sys.argv 脱敏副本：--api-key 的值替换为 ***，供 run_meta 落盘溯源。"""
    out, hide = [], False
    for a in sys.argv:
        out.append("***" if hide else a)
        hide = a == "--api-key"
    return out


def _read_ids(path: str) -> list:
    """读 image_id 名单（每行一个，# 开头为注释，空行忽略），去重保序。"""
    ids = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            s = line.split("#", 1)[0].strip()
            if s and s not in ids:
                ids.append(s)
    return ids


def _read_rows(csv_path) -> list:
    """读已有 wash CSV（无文件/无 image_id 的行剔除）。"""
    if not os.path.exists(csv_path):
        return []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("image_id")]


def resume_state(csv_path) -> tuple:
    """读已有 wash CSV，返回 (成功 image_id 集, 失败 image_id 集)，只读一轮。

    关键修正：断点续洗的跳过集**只认 status=ok**。旧实现收集 CSV 里全部 image_id
    不看状态，一次 key 填错/模型选错就会让整批 error/empty_response/parse_error 行
    永久霸占名单，重跑全变 skipped，不删文件就再也洗不出东西。失败是一过性状态，
    必须重试。需要旧行为时传 --keep-failed。
    """
    rows = _read_rows(csv_path)
    ok = {r["image_id"] for r in rows if _is_ok(r)}
    bad = {r["image_id"] for r in rows if not _is_ok(r)}
    return ok, bad


def prune_stale(csv_path, sample_ids: set) -> int:
    """重写 wash CSV：清掉“本次会被重跑”的失败行，返回清理条数。

    失败行原地留着，重试就会追加一条同 image_id 的新行；下游按 image_id join 会撞重。
    成功行、以及不在本次样本内的行原样保留。先写 .tmp 再 os.replace，
    中途断电/杀进程也不会把已有成果写坏。原始响应 JSONL 不去重，
    它定位为逐步 attempt 日志，保留失败记录对诊断有用。
    """
    rows = _read_rows(csv_path)
    if not rows:
        return 0
    keep = [r for r in rows if _is_ok(r) or r["image_id"] not in sample_ids]
    dropped = len(rows) - len(keep)
    if not dropped:
        return 0
    tmp = csv_path.parent / (csv_path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(keep)
    os.replace(tmp, csv_path)
    return dropped


def _split_jsonl(jsonl_path, cur_ver: str) -> tuple:
    """按 prompt_version 切分原始响应 JSONL。

    返回 (当前版本行列表, {旧版本: 行列表}, 无法归属行数)。解析失败或缺
    prompt_version 的行一律留在主文件（宁可混着也不丢数据），单独计数告警。
    """
    if not jsonl_path.exists():
        return [], {}, 0
    keep, old, orphan = [], {}, 0
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                ver = str(json.loads(s).get("prompt_version", "")).strip()
            except Exception:
                ver = ""
            if not ver:
                orphan += 1
                keep.append(s)
            elif ver == cur_ver:
                keep.append(s)
            else:
                old.setdefault(ver, []).append(s)
    return keep, old, orphan


def archive_other_versions(csv_path, jsonl_path, cur_ver: str) -> tuple:
    """把旧 prompt_version 的 CSV 行与 JSONL 原始响应成对移进 outputs/wash_archive/。

    为什么必需：改了提示词口径后，新旧标签混在同一列里下游无法分割；而那批旧行是
    花过 API 额度的，不能直接丢——它们正好是 A/B 对比的基线。CSV 与 JSONL 必须同版本
    归档：只归 CSV 会让主表是纯新版、原始响应却混着旧版，溯源链断掉；且 JSONL 只追加
    不归档会无界膨胀（实测 ~0.73KB/张，全量 8165 张一轮 ~5.8MB）。
    --no-resume 也先归档，避免 "w" 覆写抹掉旧基线。主文件重写走 .tmp + os.replace，
    中断不伤已有成果。返回 (CSV 归档条数, JSONL 归档条数, 归档文件路径列表)。
    注：切回旧版本时主表已空，会全量重洗，要复用旧结果就把归档文件拷回主表名。
    """
    rows = _read_rows(csv_path)
    keep = [r for r in rows if str(r.get("prompt_version", "")).strip() == cur_ver]
    old = [r for r in rows if str(r.get("prompt_version", "")).strip() != cur_ver]
    jkeep, jold, jorphan = _split_jsonl(jsonl_path, cur_ver)
    if not old and not jold:
        return 0, 0, []
    if jorphan:
        log.warning("[version] JSONL 有 %s 行缺 prompt_version/解析失败，保留在主文件不归档", jorphan)

    arch_dir = csv_path.parent / common.WASH_ARCHIVE_NAME
    arch_dir.mkdir(parents=True, exist_ok=True)
    files = []
    by_ver = {}
    for r in old:
        by_ver.setdefault(str(r.get("prompt_version", "")).strip() or "unknown", []).append(r)
    for ver, group in by_ver.items():
        arch = arch_dir / f"{csv_path.stem}_{ver}{csv_path.suffix}"
        new = not arch.exists()
        with open(arch, "a", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerows(group)
        files.append(arch)
    for ver, lines in jold.items():
        arch = arch_dir / f"{jsonl_path.stem}_{ver}{jsonl_path.suffix}"
        with open(arch, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        files.append(arch)

    # 主文件原子重写：只留当前口径（JSONL 额外保留无法归属的行）
    if old:
        tmp = csv_path.parent / (csv_path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(keep)
        os.replace(tmp, csv_path)
    if jold:
        tmp = jsonl_path.parent / (jsonl_path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            if jkeep:
                f.write("\n".join(jkeep) + "\n")
        os.replace(tmp, jsonl_path)
    return len(old), sum(len(v) for v in jold.values()), files


def main() -> int:
    ap = argparse.ArgumentParser(description="Data_Cleaning ⑤VLM 预标（云端 VL 五类伪标签）")
    ap.add_argument("--total", type=int, default=None, help="覆盖抽样总数")
    ap.add_argument("--model", default=None, help="覆盖视觉模型 id（必须支持图片输入）")
    ap.add_argument("--base-url", default=None, help="覆盖 OpenAI 兼容 endpoint")
    ap.add_argument("--api-key", default=None, help="API key（缺省读环境变量，勿写进文件）")
    ap.add_argument("--reasoning-effort", default=None,
                    choices=["none", "minimal", "low", "medium", "high"],
                    help="GPT 系思考强度（OpenAI reasoning_effort）；不传=模型默认档。仅对支持的模型生效")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--mode", default=None, choices=["random", "stratified"],
                    help="抽样模式：random=按类别候选随机抽（默认）；stratified=按 alloc 分层配额")
    ap.add_argument("--stratum", default=None,
                    help="定向直抽某个 stratum（如 negative/blackbox），绕开 cand_* 候选过滤；"
                         "用于负例池可信度这类定向实验，优先于 --mode")
    ap.add_argument("--ids-file", default=None,
                    help="只洗名单里的 image_id（每行一个，export_rep_ids.py 生成）；优先于 --mode/--stratum。"
                         "用于代表图打标：名单已按内容组去重，洗完不会出现同图多份标签")
    ap.add_argument("--tag", default=None,
                    help="给本次产物文件名加后缀（wash_pseudo_<tag>.csv），把不同抽样池/实验分开存，"
                         "避免负例池实验与纵深 A/B 混在同一张表里")
    ap.add_argument("--dry-run", action="store_true", help="只抽样+校验图片定位，不调 API")
    ap.add_argument("--no-resume", action="store_true", help="不跳过已洗 image_id，从头重洗")
    ap.add_argument("--keep-failed", action="store_true",
                    help="旧行为：把失败行也当作已完成（默认失败行会自动重跑）")
    ap.add_argument("--log-level", default="info",
                    choices=["debug", "info", "warning", "error", "quiet"])
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    setup_logging(args.log_level)

    cfg = common.load_config().get("wash", {})
    api = dict(cfg.get("api", {}))
    samp = dict(cfg.get("sample", {}))
    if args.model:
        api["model"] = args.model
    if args.base_url:
        api["base_url"] = args.base_url
    if args.reasoning_effort:
        api["reasoning_effort"] = args.reasoning_effort
    if args.seed is not None:
        samp["seed"] = args.seed
    api.setdefault("base_url", "https://dashscope.aliyuncs.com/compatible-mode/v1")

    mode = str(args.mode or samp.get("mode", "random")).lower()
    seed = int(samp.get("seed", common.load_config().get("seed", 42)))
    rows = common.read_csv(common.WORKLIST_PATH)
    if args.ids_file:
        # 名单模式：不再抽样，只洗名单内的图（代表图清单由 export_rep_ids.py 按内容组生成）。
        wanted = _read_ids(args.ids_file)
        if not wanted:
            log.error("[sample] 名单为空：%s", args.ids_file)
            return 2
        id_set = set(wanted)
        picked = [r for r in rows if r.get("image_id") in id_set]
        missing = len(id_set - {r.get("image_id") for r in picked})
        if missing:
            log.warning("[sample] 名单里 %s 个 id 不在 worklist，跳过", missing)
        mode = "ids"
        log.info("[sample] 名单模式 %s：名单 %s 个 id，worklist 命中 %s 张", args.ids_file, len(id_set), len(picked))
    elif args.stratum:
        # 定向直抽：negative/blackbox 池的 cand_* 全为 0，走 random 模式会抽到 0 张，
        # 所以这里绕开候选过滤，直接按 stratum 取池。用于"业务「无」能不能当负例"这类实验。
        pool = [r for r in rows if r.get("stratum") == args.stratum]
        if not pool:
            log.error("[sample] worklist 里没有 stratum=%s 的行", args.stratum)
            return 2
        total = args.total if args.total is not None else int(samp.get("total", 50))
        picked = random.Random(seed).sample(pool, min(int(total), len(pool)))
        mode = f"stratum:{args.stratum}"
        log.info("[sample] 定向 stratum=%s 池=%s 张，抽 %s 张", args.stratum, len(pool), len(picked))
    elif mode == "stratified":
        alloc = dict(samp.get("alloc", {}))
        total = args.total if args.total is not None else int(samp.get("total", sum(alloc.values())))
        if total != sum(alloc.values()):
            base = sum(alloc.values()) or 1
            alloc = {k: max(1, round(v * total / base)) for k, v in alloc.items()}
        picked = sample_stratified(rows, alloc, seed)
        log.info("[sample] 分层模式 worklist=%s 行，抽 %s 张（配额 %s）", len(rows), len(picked), alloc)
    else:
        cats = list(samp.get("categories", ["empty_bottle", "depth", "scene"]))
        total = args.total if args.total is not None else int(samp.get("total", 50))
        picked = sample_random(rows, cats, total, seed)
        log.info("[sample] 随机模式 worklist=%s 行，类别=%s，抽 %s 张", len(rows), cats, len(picked))

    # 校验图片定位（dry-run 也做）：canonical_path 相对 Data_Cleaning 根。缺失剔除并告警。
    valid = []
    for r in picked:
        cp = r.get("canonical_path", "")
        abs_img = common.ROOT / cp.replace("/", os.sep)
        if abs_img.exists():
            r["_abs_img"] = str(abs_img)
            valid.append(r)
        else:
            log.warning("[sample] canonical 缺失，剔除：%s", abs_img)
    log.info("[sample] 图片定位成功 %s/%s", len(valid), len(picked))

    # 产物名：--tag 给文件加后缀，不同实验各存一份（否则两个抽样池的行会混进同一张表）。
    tag = f"_{args.tag}" if args.tag else ""
    base, ext = os.path.splitext(cfg.get("output_csv", "wash_pseudo.csv"))
    jbase, jext = os.path.splitext(cfg.get("output_jsonl", "wash_pseudo_raw.jsonl"))
    csv_path = common.OUTPUTS / f"{base}{tag}{ext}"
    jsonl_path = common.OUTPUTS / f"{jbase}{tag}{jext}"

    if args.dry_run:
        print("=" * 60)
        print(f"[DRY-RUN] 计划洗 {len(valid)} 张，不调用 API。模式={mode}")
        print("分层(stratum)分布：")
        for s, n in Counter(r.get("stratum") for r in valid).items():
            print(f"  {s:14s}: {n}")
        if mode == "random":
            print("摆拍类别候选命中（可共现，一张可属多类）：")
            for c in samp.get("categories", ["empty_bottle", "depth", "scene"]):
                col = "cand_" + c
                n = sum(1 for r in valid if str(r.get(col, "0")).strip() == "1")
                print(f"  {c:14s}: {n}")
        print("样例（前 5 张 canonical 绝对路径）：")
        for r in valid[:5]:
            print(f"  [{r.get('stratum')}] {r['_abs_img']}")
        print(f"输出将落：{csv_path}")
        print("确认无误后去掉 --dry-run，并填好 wash.api.model + 设环境变量 API key 再正式洗。")
        return 0

    if not str(api.get("model") or "").strip():
        log.error("[config] config.json 的 wash.api.model 为空。必须填**视觉模型** id"
                  "（如 qwen-vl-max / qwen3-vl-plus）；文本旗舰 qwen-max 系看不了图。")
        return 2
    # key 优先级：--api-key > 真实环境变量 > 仓库根 .env（load_env 用 setdefault 不覆盖已有变量）
    env_files = common.load_env()
    if env_files:
        log.info("[config] 已加载 %s", ", ".join(str(p) for p in env_files))
    api_key = args.api_key or os.environ.get(str(api.get("api_key_env", "DASHSCOPE_API_KEY")), "")
    if not api_key:
        log.error("[config] 未提供 API key。在 %s 写 %s=sk-xxxx（或设同名环境变量 / 传 --api-key），"
                  "key 勿写进 config.json（该文件被 git 跟踪）。",
                  common.ENV_CANDIDATES[0], api.get("api_key_env", "DASHSCOPE_API_KEY"))
        return 2

    common.ensure_dirs()
    # 口径升级先归档：旧 prompt_version 的行移出主表存为基线，本次全量重洗（A/B 对比用）。
    cur_ver = str(cfg.get("prompt_version", PROMPT_VERSION))
    if cur_ver != PROMPT_VERSION:
        # 提示词正文来自代码常量，版本号若只在代码里升级而 config 未同步，产物会被打上旧版本号（溯源失真）。
        log.warning("[version] config.json wash.prompt_version=%s 与代码 PROMPT_VERSION=%s 不一致，"
                    "产物按 config 记为 %s；改过 WASH_PROMPT 请同步两者", cur_ver, PROMPT_VERSION, cur_ver)
    archived, arch_jsonl, arch_files = archive_other_versions(csv_path, jsonl_path, cur_ver)
    if archived or arch_jsonl:
        log.warning("[version] 口径=%s：CSV %s 行 + 原始响应 %s 条已归档到 %s/，本次重洗",
                    cur_ver, archived, arch_jsonl, arch_files[0].parent.name)
        for p in arch_files:
            log.info("[version]   基线文件：%s", p)
    # 断点续洗：只认 status=ok 为已完成；上次的失败行先清出 CSV 再重跑，避免同 id 重复行。
    ok_ids, failed_ids = resume_state(csv_path)
    sample_ids = {r.get("image_id", "") for r in valid} - {""}
    retried = dropped = 0
    if args.no_resume:
        done = set()
        log.info("[resume] --no-resume：CSV 从头覆写，%s 张全洗", len(valid))
    elif args.keep_failed:
        done = ok_ids | failed_ids
        log.info("[resume] --keep-failed：已有 %s 行（含失败）全部跳过", len(done))
    else:
        done = ok_ids
        retried = len((sample_ids & failed_ids) - ok_ids)
        dropped = prune_stale(csv_path, sample_ids)
        if done:
            log.info("[resume] 已成功 %s 张，本次跳过", len(done))
        if retried:
            log.info("[resume] 上次失败 %s 张 → 本次重跑（已从 CSV 清出 %s 条旧失败行）",
                     retried, dropped)
    # 每次运行独立产物目录：总账(主CSV/JSONL)继续承担断点续洗/版本归档/下游join，
    # runs/<时间>_<模型>_<模式>/ 只装本次增量与配置快照，便于溯源、区分与清理。
    run_ts = time.strftime("%Y%m%d_%H%M%S")
    safe_mode = mode.replace(":", "_")
    run_name = f"{run_ts}_{api['model']}_{safe_mode}" + (f"_{args.tag}" if args.tag else "")
    run_dir = common.OUTPUTS / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    inc_csv_path = run_dir / "increment.csv"
    inc_jsonl_path = run_dir / "increment.jsonl"
    run_meta = {
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "command": _masked_argv(),
        "model": api["model"],
        "prompt_version": cur_ver,
        "mode": mode,
        "tag": args.tag or "",
        "sample_planned": len(valid),
        "stratum_dist": dict(Counter(r.get("stratum") for r in valid)),
        "ledger_csv": str(csv_path),
        "ledger_jsonl": str(jsonl_path),
        # 记录实际生效值（含 --base-url/--model/--reasoning-effort 等 CLI 覆盖），而非 config 原值。
        "api_effective": {k: v for k, v in api.items() if k != "api_key"},
        "sample_effective": {k: samp[k] for k in ("mode", "seed", "total", "alloc", "categories") if k in samp},
        "wash_config": cfg,
    }

    new_file = not csv_path.exists() or args.no_resume
    fcsv = open(csv_path, "w" if args.no_resume else "a", encoding="utf-8-sig", newline="")
    writer = csv.DictWriter(fcsv, fieldnames=CSV_FIELDS)
    if new_file:
        writer.writeheader()
    fjsonl = open(jsonl_path, "w" if args.no_resume else "a", encoding="utf-8")
    fcsv_inc = open(inc_csv_path, "w", encoding="utf-8-sig", newline="")
    writer_inc = csv.DictWriter(fcsv_inc, fieldnames=CSV_FIELDS)
    writer_inc.writeheader()
    fjsonl_inc = open(inc_jsonl_path, "w", encoding="utf-8")

    stats = Counter()
    label_dist = {k: Counter() for k in ("scene", "depth", "empty", "screen")}
    delay = float(api.get("delay_seconds", 1.0))
    try:
        for i, r in enumerate(valid, 1):
            iid = r.get("image_id", "")
            if iid in done:
                stats["skipped"] += 1
                continue
            try:
                im = Image.open(r["_abs_img"]).convert("RGB")
            except Exception as e:
                log.error("[img] 打开失败 %s：%s", r["_abs_img"], e)
                stats["img_error"] += 1
                continue
            log.info("[%s/%s] %s stratum=%s 调用 %s ...",
                     i, len(valid), iid, r.get("stratum"), api["model"])
            res = call_cloud(api, im, api_key)
            status = res["status"]
            stats[status] += 1
            row = {k: "" for k in CSV_FIELDS}
            row.update({
                "image_id": iid, "image_path": r.get("image_path", ""),
                "canonical_path": r.get("canonical_path", ""), "stratum": r.get("stratum", ""),
                "label_source": "vlm_pseudo", "model": api["model"],
                "prompt_version": cfg.get("prompt_version", PROMPT_VERSION),
                "status": status, "error": res.get("error", ""),
                "washed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
            if status == "ok":
                p = res["parsed"]
                for k in ("empty_bottle", "depth_insufficient", "scene_error",
                          "is_screen", "scene", "evidence", "confidence"):
                    row[k] = p.get(k, "")
                # 缺字段可见化：模型漏输标签字段时告警+记录，对应标签已置 unknown（不当负例）。
                missing = [k for k in ("empty_bottle", "depth_insufficient", "scene_error", "is_screen")
                           if p.get(k) is None]
                if missing:
                    row["missing_fields"] = ";".join(missing)
                    log.warning("[wash] %s 模型缺字段 %s → 对应标签置 unknown（绝不当负例）", iid, missing)
                tri = derive_tri_state(p)
                row["pseudo_scene"] = tri["scene"]
                row["pseudo_depth"] = tri["depth"]
                row["pseudo_empty"] = tri["empty"]
                row["pseudo_screen"] = tri["screen"]
                row["scene_disagree"] = tri["disagree"]
                for k in ("scene", "depth", "empty", "screen"):
                    v = tri[k]
                    label_dist[k]["unknown" if v == "" else ("pos" if v == 1 else "neg")] += 1
            writer.writerow(row)
            fcsv.flush()
            writer_inc.writerow(row)
            fcsv_inc.flush()
            jline = json.dumps({"image_id": iid, "stratum": r.get("stratum"),
                                "status": status, "model": api["model"],
                                "prompt_version": cur_ver,
                                "raw": res.get("raw", ""),
                                "parsed": res.get("parsed", {})}, ensure_ascii=False) + "\n"
            fjsonl.write(jline)
            fjsonl.flush()
            fjsonl_inc.write(jline)
            fjsonl_inc.flush()
            if delay > 0:
                time.sleep(delay)
    finally:
        fcsv.close()
        fjsonl.close()
        fcsv_inc.close()
        fjsonl_inc.close()

    run_meta.update({
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stats": dict(stats),
        "label_dist": {k: dict(c) for k, c in label_dist.items()},
        "retried_failed": retried,
        "stale_rows_pruned": dropped,
    })
    with open(run_dir / "run_meta.json", "w", encoding="utf-8") as f:
        json.dump(run_meta, f, ensure_ascii=False, indent=2)

    print("=" * 60)
    print(f"洗数据完成：{dict(stats)}")
    if retried:
        print(f"本次重跑历史失败 {retried} 张（已从 CSV 清出 {dropped} 条旧失败行）")
        print("失败原因逐条见 wash_pseudo.csv 的 error 列 / wash_pseudo_raw.jsonl 的 raw 字段。")
    print("三态伪标签分布（pos/neg/unknown，unknown 排除出训练）：")
    for k, c in label_dist.items():
        print(f"  {k:8s}: {dict(c)}")
    print(f"伪标签 CSV : {csv_path}")
    print(f"原始响应   : {jsonl_path}")
    print(f"本次运行目录: {run_dir}")
    print("提醒：这是训练伪标签，不是评估真值；评估集须人工签认，严禁拿本输出自评。")
    common.bump_summary("step5_wash", {
        "stats": dict(stats),
        "label_dist": {k: dict(c) for k, c in label_dist.items()},
        "retried_failed": retried, "stale_rows_pruned": dropped,
        "model": api["model"], "prompt_version": cfg.get("prompt_version", PROMPT_VERSION),
        "mode": mode, "csv": str(csv_path), "run_dir": str(run_dir),
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())