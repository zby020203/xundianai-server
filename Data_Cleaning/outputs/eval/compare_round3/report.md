# Round3 微调前后对比评估报告

- 生成时间：2026-12-11 13:31:00
- 测试集：sft_test.json（290 张，内容组切分 v2，锁定于 2026-12-10 13:22:34）
- 问卷版本：vlm_v3_full；VLM 推理：4bit NF4 serving（两臂同口径）

## 实验臂配置

| 臂 | CV 预筛（DINOv2） | VLM | compensations |
|---|---|---|---|
| vlm_base | 不参与 | 原始基座 | [] |
| vlm_round3 | 不参与 | round3 merged | [] |
| e2e_before | 头未训（head_path 空，全放行） | 原始基座 | 现网生产值 |
| e2e_after | 头已训（heads.npz） | round3 merged | [] |

detector 两臂均架构关闭；embedder/检索索引两臂相同（非实验变量）。

## 1. VLM 单模型对比（纯模型收益，两臂 compensations=[]）

| 指标 | 前 | 后 | 差值 |
|---|---|---|---|
| 准确率(可判) | 0.8686 | 0.9241 | +0.0555 |
| macro-F1 | 0.6038 | 0.8579 | +0.2541 |
| 弃权率 | 0.0552 | 0.0000 | -0.0552 |
| 覆盖率 | 0.9448 | 1.0000 | +0.0552 |
| 场景错误pos.precision | 0.7778 | 0.9722 | +0.1944 |
| 场景错误pos.recall | 0.1707 | 0.6250 | +0.4543 |
| 场景错误pos.f1 | 0.2800 | 0.7609 | +0.4809 |
| 正常neg.precision | 0.8717 | 0.9173 | +0.0456 |
| 正常neg.recall | 0.9914 | 0.9957 | +0.0043 |
| 正常neg.f1 | 0.9277 | 0.9549 | +0.0272 |

- vlm_base 单图延迟：mean 7.852s / p50 7.857s / p95 8.996s，总耗时 2277.2s
- vlm_round3 单图延迟：mean 5.654s / p50 5.676s / p95 6.18s，总耗时 1639.7s

## 2. 端到端级联对比（B 预筛 + A VLM，交付口径）

| 指标 | 前 | 后 | 差值 |
|---|---|---|---|
| 准确率(可判) | 0.8043 | 0.9310 | +0.1267 |
| macro-F1 | 0.6209 | 0.8708 | +0.2499 |
| 弃权率 | 0.0483 | 0.0000 | -0.0483 |
| 覆盖率 | 0.9517 | 1.0000 | +0.0483 |
| 场景错误pos.precision | 0.3659 | 1.0000 | +0.6341 |
| 场景错误pos.recall | 0.3488 | 0.6429 | +0.2941 |
| 场景错误pos.f1 | 0.3571 | 0.7826 | +0.4255 |
| 正常neg.precision | 0.8809 | 0.9213 | +0.0404 |
| 正常neg.recall | 0.8884 | 1.0000 | +0.1116 |
| 正常neg.f1 | 0.8846 | 0.9590 | +0.0744 |

### 分阶段耗时（mean/p50/p95，秒）

| 阶段 | 前臂 mean/p50/p95 (s) | 后臂 mean/p50/p95 (s) |
|---|---|---|
| quality | 0.01/0.01/0.03 | 0.01/0.01/0.03 |
| prescreen | 0.10/0.09/0.13 | 0.09/0.09/0.12 |
| detect | - | - |
| retrieval | 0.02/0.02/0.02 | 0.02/0.02/0.02 |
| vlm | 7.88/7.90/9.03 | 5.41/5.41/5.90 |
| total | 8.02/8.04/9.19 | 1.15/0.12/5.74 |

- e2e_before 单图总延迟：mean 8.018s / p50 8.039s / p95 9.189s，总耗时 2325.2s
- e2e_before route 分布：{'auto': 258, 'human': 32}
- e2e_before degraded 分布：{'prescreen:head_untrained': 290, 'detect:disabled': 290}
- e2e_after 单图总延迟：mean 1.153s / p50 0.123s / p95 5.738s，总耗时 334.3s
- e2e_after route 分布：{'auto': 290}
- e2e_after degraded 分布：{'detect:disabled': 290, 'vlm:prescreen_filtered': 235}

## 口径声明

- 场景错误 = scene 枚举不在陈列白名单（drink_shelf/drink_freezer/case_display/endcap）。
- 弃权（unknown/拍屏/解析失败/服务错误/转人工）单列弃权率，不进混淆矩阵。
- 端到端判负规则：预筛排除=级联主张正常；VLM ok 且白名单且非拍屏=正常；其余弃权。
- 端到端前臂 compensations 为现网生产值、后臂为 []，差值含'移除补偿层'的交付变化。
- 测试集每模型只跑一次；本报告即验收依据，调参不得重刷。

## 产物清单

- vlm_base/：predictions.csv（逐图明细）+ metrics.json + timings.csv
- vlm_round3/：predictions.csv（逐图明细）+ metrics.json + timings.csv
- e2e_before/：predictions.csv（逐图明细）+ metrics.json + timings.csv
- e2e_after/：predictions.csv（逐图明细）+ metrics.json + timings.csv
