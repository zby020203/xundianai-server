# 微调前后对比评估报告（round4 复评）

- 生成时间：2026-12-11 17:20:41
- 测试集：sft_test.json（290 张，内容组切分 v2，锁定于 2026-12-10 13:22:34）
- 问卷版本：vlm_v3_full；VLM 推理：4bit NF4 serving（两臂同口径）
- 推理参数（读自 audit/config.json，四臂同源）：temperature=0.0，image_max_side=1024；预筛阈值=0.3
- e2e_after 预筛头：20261211_scene_error_dinov2（训练池已按内容组排除锁定测试集）

## 实验臂配置

| 臂 | CV 预筛（DINOv2） | VLM | compensations |
|---|---|---|---|
| vlm_base | 不参与 | 原始基座 | [] |
| vlm_round3 | 不参与 | round3 merged | [] |
| e2e_before | 头未训（head_path 空，全放行） | 原始基座 | 现网生产值 |
| e2e_after | 头已训（20261211 重训，已排测试集） | round3 merged | [] |

detector 两臂均架构关闭；embedder/检索索引两臂相同（非实验变量）。

## 1. VLM 单模型对比（纯模型收益，两臂 compensations=[]）

| 指标 | 前 | 后 | 差值 |
|---|---|---|---|
| 准确率(可判) | 0.8686 | 0.9276 | +0.0590 |
| macro-F1 | 0.5890 | 0.8656 | +0.2766 |
| 弃权率 | 0.0552 | 0.0000 | -0.0552 |
| 覆盖率 | 0.9448 | 1.0000 | +0.0552 |
| 场景错误pos.precision | 0.8571 | 0.9730 | +0.1159 |
| 场景错误pos.recall | 0.1463 | 0.6429 | +0.4966 |
| 场景错误pos.f1 | 0.2500 | 0.7742 | +0.5242 |
| 正常neg.precision | 0.8689 | 0.9209 | +0.0520 |
| 正常neg.recall | 0.9957 | 0.9957 | +0.0000 |
| 正常neg.f1 | 0.9280 | 0.9569 | +0.0289 |

- vlm_base 单图延迟：mean 7.672s / p50 7.73s / p95 8.882s，总耗时 2224.9s
- vlm_round3 单图延迟：mean 5.716s / p50 5.73s / p95 6.338s，总耗时 1657.6s

## 2. 端到端级联对比（B 预筛 + A VLM，交付口径）

| 指标 | 前 | 后 | 差值 |
|---|---|---|---|
| 准确率(可判) | 0.8321 | 0.9172 | +0.0851 |
| macro-F1 | 0.6633 | 0.8393 | +0.1760 |
| 弃权率 | 0.0552 | 0.0000 | -0.0552 |
| 覆盖率 | 0.9448 | 1.0000 | +0.0552 |
| 场景错误pos.precision | 0.4359 | 1.0000 | +0.5641 |
| 场景错误pos.recall | 0.4146 | 0.5714 | +0.1568 |
| 场景错误pos.f1 | 0.4250 | 0.7273 | +0.3023 |
| 正常neg.precision | 0.8979 | 0.9070 | +0.0091 |
| 正常neg.recall | 0.9056 | 1.0000 | +0.0944 |
| 正常neg.f1 | 0.9017 | 0.9512 | +0.0495 |

### 分阶段耗时（mean/p50/p95，秒）

| 阶段 | 前臂 mean/p50/p95 (s) | 后臂 mean/p50/p95 (s) |
|---|---|---|
| quality | 0.01/0.01/0.03 | 0.01/0.01/0.03 |
| prescreen | 0.10/0.09/0.12 | 0.09/0.09/0.11 |
| detect | - | - |
| retrieval | 0.02/0.02/0.02 | 0.02/0.02/0.02 |
| vlm | 7.69/7.74/8.81 | 5.46/5.41/6.07 |
| total | 7.82/7.87/8.98 | 1.14/0.12/5.78 |

- e2e_before 单图总延迟：mean 7.823s / p50 7.871s / p95 8.98s，总耗时 2268.8s
- e2e_before route 分布：{'auto': 258, 'human': 32}
- e2e_before degraded 分布：{'prescreen:head_untrained': 290, 'detect:disabled': 290}
- e2e_after 单图总延迟：mean 1.144s / p50 0.123s / p95 5.785s，总耗时 331.9s
- e2e_after route 分布：{'auto': 290}
- e2e_after degraded 分布：{'detect:disabled': 290, 'vlm:prescreen_filtered': 236}

## 口径声明

- 场景错误 = scene 枚举不在陈列白名单（drink_shelf/drink_freezer/case_display/endcap）。
- 弃权（unknown/拍屏/解析失败/服务错误/转人工）单列弃权率，不进混淆矩阵。
- 端到端判负规则：预筛排除=级联主张正常；VLM ok 且白名单且非拍屏=正常；其余弃权。
- 端到端前臂 compensations 为现网生产值、后臂为 []，差值含'移除补偿层'的交付变化。
- e2e_after 预筛头训练池已按内容组排除锁定测试集（md5 相同 ∪ dHash<=6），预筛环节无泄露。
- 测试集每模型只跑一次；本报告即验收依据，调参不得重刷。

## 产物清单

- vlm_base/：predictions.csv（逐图明细）+ metrics.json + timings.csv
- vlm_round3/：predictions.csv（逐图明细）+ metrics.json + timings.csv
- e2e_before/：predictions.csv（逐图明细）+ metrics.json + timings.csv
- e2e_after/：predictions.csv（逐图明细）+ metrics.json + timings.csv
