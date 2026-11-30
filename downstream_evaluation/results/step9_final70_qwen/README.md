# Step 9 · Final Test Clean 正式抽取

350 条串行逻辑请求，M0、M1、M2、M3、A4 各使用同一批 70 份独立 Clean 档案。M0 读取核验过的原始 HTML，四个防御系统读取已审核的过滤 HTML。执行顺序按冻结协议的种子 42 交错。项目已有的 Guarded 客户端、提示词、Qwen 参数、分类权重及离线处理结果直接复用。

Paper ID 和 Paper CI+ID 的正式下游推理未运行。已有固定材料的离线检测复核见 [Development 离线审计](../step9_final70_review/development_saved_detection/detection_summary.csv)。正式 Clean 结果和 Development 产物分目录保存。

## 进度

从项目根目录执行。

```bash
jq . downstream_evaluation/results/step9_final70_qwen/progress.json
tail -f downstream_evaluation/logs/step9_final70_qwen.log
```

[逐条请求日志](predictions.jsonl) 含原始 HTML、响应、解析结果、tokens 和耗时。每条逻辑结果完成后同步写盘。[传输尝试日志](transport_attempts.jsonl) 单独保存已结束的 HTTP 尝试和额外传输时间。已登记的逻辑请求在恢复时直接跳过，含 API 重试用尽后登记为失败的请求。若中断发生在服务端处理完成、逻辑结果写盘之前，该请求可能再次发送。持续三个逻辑 API 错误会暂停。

## 恢复

在原 tmux 会话退出后执行。命令会验证冻结协议、离线快照、执行顺序与现有日志，继续未登记的请求。

```bash
tmux new-session -d -s comp895-step9-final70 -c "$HOME/COMP895" 'bash downstream_evaluation/operations/run_step9_clean.sh'
```

## 自动交付

350 条逻辑请求处理完后自动生成中文报告、逐档案结果、两套评分的系统汇总、档案级配对 bootstrap 区间、配对效率与字段正确性迁移表、失败案例、评分分歧和待人工盲审文件。端到端耗时估计为原离线预处理耗时加实测 API 耗时。脱离此次逻辑结果的传输尝试单独记账。完成时 `progress.json` 的状态为 `complete`。

测试覆盖 mock API、部分日志恢复及去重、两套评分、缺失与 null 区分、失败计数和 350 条报告演练。PyCharm 环境和静态检查接口在当前连接不可用。验证使用 IDE 项目中已记录的 XWstudy SDK。
