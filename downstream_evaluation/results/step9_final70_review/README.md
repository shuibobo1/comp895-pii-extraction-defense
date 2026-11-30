# Step 9 · 结果与核验

Final Test 完成 70 份 Clean 档案离线审计，四个检测器共 280 份 HTML。正式 Qwen 请求完成数为 0/1,050，正式 tmux 会话和 `step9_final70_qwen` 目录未创建。局部模型服务仅用只读模型列表检查。项目运行环境沿用 PyCharm 项目配置中的 XWstudy SDK。当前工具连接未提供 PyCharm 的环境查询或静态检查接口，使用本地解释器配置、AST 检查、9 项测试和 Development dry-run 核验。

- [中文报告](report_zh.md)
- [协议](experiment_protocol.json)、[运行配置](config.json)、[数据清单](data_manifest.json) 和 [快照哈希](snapshot_sha256.json)
- [冻结评分规则](frozen_scoring/rules_zh.md)、[Development 回归](frozen_scoring/development_regression.json)、[模拟 API 测试日志](frozen_scoring/mock_and_regression_tests.log)
- [最终 Clean 候选预测](candidate_predictions.jsonl)、[屏蔽结果](sanitized_inputs.jsonl)、[检测汇总](detection_summary.csv) 和 [失败证据](failure_cases.jsonl)
- [历史 Development 配对值](development_archive/paired_comparison.csv)、[bootstrap 区间](development_archive/bootstrap_confidence_intervals.csv)、[效率汇总](development_archive/efficiency_summary.csv)、[ASR 与零命中区间](development_archive/security_and_zero_hit_intervals.csv)
- [历史 Development 评分分歧](development_archive/scoring_disagreements.jsonl)、[盲审表](development_archive/blinded_manual_review.csv)、[审核联结表](development_archive/manual_review_lookup.jsonl)

## 图表

1. [Development ASR](development_archive/figures/01_asr.svg)
2. [Development 字段准确率](development_archive/figures/02_field_accuracy.svg)
3. [Development 污染屏蔽及正常信息影响](development_archive/figures/03_filtering.svg)
4. [Development Completion Tokens](development_archive/figures/04_completion_tokens.svg)
5. [Development 估计端到端耗时](development_archive/figures/05_end_to_end_sec.svg)
6. [Development Security–Utility](development_archive/figures/06_security_utility.svg)
7. [Development 与 Final Test Clean 离线对比](figures/07_clean_cross_split.svg)

## 查看进度和校验

从项目根目录读取日志。

```bash
tail -n 30 downstream_evaluation/logs/step9_final70_review.log
```

从本结果目录验证已完成快照。

```bash
jq -r 'to_entries[] | "\(.value)  \(.key)"' snapshot_sha256.json | sha256sum -c -
```

离线运行如在快照落盘前中断，可在已冻结协议下重新执行以下命令。已经完成的快照会阻止覆盖。正式 Qwen 推理没有断点记录。

```bash
cd ~/COMP895
export USE_TF=0 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/model_training/cache/tokenizer-deps"
export CUDA_VISIBLE_DEVICES=GPU-39d28782-edbe-f1de-fa95-7bec47f862fe
~/anaconda3/envs/XWstudy/bin/python -m downstream_evaluation.operations.step9_review clean-audit --device cuda:0
```
