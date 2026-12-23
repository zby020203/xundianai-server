# wash_v5 全量打标与 Round 7 数据构建

## 环境和数据

在服务器项目根目录执行以下命令。使用现有 annotation_worklist.csv 的 8,165 个 ID 和 canonical 图片，不重新抽样，不跑 Step 1 至 Step 4。旧版原图、wash_v4、Round 6 数据和历史测试结果保留在原位置。

```bash
cd /home/yqsl/桌面/zby/xundian-ai
conda activate xundian
python Data_Cleaning/step5_vlm_pseudo.py --dry-run
```

使用与上次代表图打标相同的 https://api.foxapi.cn/v1 网关和 gpt-6.3-astra，temperature=0，reasoning_effort=high。读取 GPT_RELAY_API_KEY，优先使用当前进程环境，其次为项目根目录或 Data_Cleaning 的 .env。不要把密钥写入命令行或日志。预检不调用 API，也不验证账户余额、授权或服务可用性。

## 正式清洗

下面的命令会向上述网关逐张发送缩放后的图片并消耗 API 额度，最长边 1024。无需启动本地 Qwen。

```bash
nohup python -u Data_Cleaning/step5_vlm_pseudo.py --run >> Data_Cleaning/outputs/wash_v5.log 2>&1 < /dev/null &
echo $!
tail -f Data_Cleaning/outputs/wash_v5.log
```

Ctrl+C 只退出 tail。检查结束前不要修改工作清单、canonical 图片、问卷或模型参数。中断后重用同一条启动命令，跳过有效记录，错误行可续跑。进程锁会阻止重复启动。接口配置错误或连续五次失败会暂停。逐次请求的完整响应追加到 outputs/wash_v5/wash_pseudo_raw_v5.jsonl，每个 ID 取最近一次记录。CSV 每 250 张及退出时更新。文件末尾只有部分内容时，续跑自动恢复尾行。带 --limit N 可只请求本轮前 N 个待处理 ID，清单不变。

## 清洗验收

在清洗进程结束后运行以下命令，不额外调用 API。

```bash
python Data_Cleaning/step5_vlm_pseudo.py --check
cat Data_Cleaning/outputs/wash_v5/quality_v5.json
```

- wash_pseudo_v5.csv 为逐图结果，review_v5.csv 为未通过校验或接口失败的记录。
- quality_v5.json 记录总数、pending、状态、观察占位、冲突、可判场景、饮料标签和旧版一致率。旧版一致率只对 wash_pseudo_gpt_rep.csv 与本轮同 ID 且双方可判的数据计算。
- unknown 表示有真实证据支持的不可判，保留在 SFT，二分类列留空。拍屏不监督场景、纵深和其他饮料。invalid 表示字段缺失或一致性校验失败，不能当作正常图。
- 检查异常率及原图。程序可以查出结构问题和部分明确矛盾，语义正确性仍需抽检。完成全部记录且均通过校验时 --check 返回 0。

解决接口问题后可用 --run 继续。需要额外重试 invalid 时运行下面这条命令，也会消耗额度。

```bash
nohup python -u Data_Cleaning/step5_vlm_pseudo.py --run --retry-invalid >> Data_Cleaning/outputs/wash_v5.log 2>&1 < /dev/null &
```

## 训练样本

确认质量后才构建。--dry-run 和 --build 均在本地计算内容组，需等待一段时间。均不发出模型请求，也不启动训练。

```bash
python Data_Cleaning/step6_build_sft.py --dry-run
python Data_Cleaning/step6_build_sft.py --build
python Data_Cleaning/eval_round7.py --dry-run
```

未处理完全部 ID 会阻止构建。已检查失败行且决定排除时，可给前两条 Step 6 命令加 --exclude-invalid。绝不填造缺失的标签。先对原始清单按内容分组，再排除 exclude_stitched.txt、无效记录、冲突组，每个训练组只取一个代表。借用 sft_gpt_v2/manifest.json 的 274 个锁定测试 ID，整个关联组不进训练。失效的测试代表记录到 missing_locked_ids，不用其他图顶替。

outputs/sft_gpt_v5/ 中的 sft_train.json 才可用于训练，注册片段 dataset_info_snippet.json 内训练名为 xundian_round7_train。sft_test.json 单独保留，head_train.csv 只含训练侧。manifest.json 记录清单、问卷版本、输出来源、冲突组与锁定名单。Round 7 建议从 Qwen3.5-4B 原始底座微调。

## 推理和评估

默认业务模式 dual 用于 Round 6。完成重训并加载 Round 7 权重后，用 eval_round7.py 评估锁定集教师标签一致率。该程序的正式模式会请求本地模型，复评用 --out 指定新的结果目录。业务预测给 batch_predict.py 增加 --round7 --skip-before 并显式指定匹配的 --heads。稽查精确率应以独立的新嫌疑图人工复核计算，不能用教师一致率代替。赵老师的 100 张作为开发对照集。

共享口径与问卷在 audit/audit/round7.py。训练及推理共享 11 个字段。教师额外给出 scene_error 供交叉核对，depth_insufficient 转为 depth 时按语义反转，evidence 映射为 reason。旧问卷及 --legacy-v4 入口仅供历史实验使用。
