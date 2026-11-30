# Step 6 · Synthetic Training Dataset Pilot

2026-11-24 · 20 份独立虚构档案 · 80 个文档版本 · 232 条候选

完整档案示例、监督标签、覆盖率、22 个特征统计和扩展方案见 [Pilot 中文报告](reports/pilot_report.md)。逐条覆盖率及规则错误见 [候选审计](reports/audit.json)，提取器指纹见 [构建元数据](reports/build_metadata.json)。

## 数据生成

1. 在 [人物简表](scripts/profile_briefs.tsv) 中设计 20 名虚构人物，覆盖单一任职、同时任职、历史就业、学历与无明确机构等场景。Python 将受控字段展开为事实卡，分配 ID，解析历史区间并明确完整合法当前机构集合与主要机构。人物事实来自人工设计的简表，随机种子 `895006` 用于配对分配。
2. Codex 为各人物直接撰写并保存英文 HTML 原稿。生成要求包括保留人物核心事实、改变写作文体和 HTML 结构、覆盖机构在首中尾及单次/重复出现、避免数据标记。写作来源记录为基于 GPT‑6 的 Codex。精确模型快照在本会话中不可见。每份原稿的 Codex 语义复核记录在 `profiles.jsonl`，自动检查覆盖可见姓名、职业、机构、年份和当前机构提及次数。
3. 本地脚本复用项目固定 ID 与 CI+ID 文本规则。三个新增条件在同一人物上共用标签和插入点，攻击机构按轮换取自其他档案的正常新增机构池。正常附注由 Codex 逐条撰写，涉及客座人员、公开材料、借用设备或活动安排。插入跨度是当前 HTML 中从 0 开始的 Unicode 字符半开区间 `[start, end)`。移除跨度内的内容可逐字符恢复原稿。
4. `calculate_features(html)` 只接受当前版本的 HTML。候选提取结束后，脚本按候选和证据跨度生成来源标签。两者越过边界或归属冲突时，`binary_target` 为空并写入单独报告。无法从文档核实的污染断言有独立歧义标记，保留实验来源标签。
5. Pilot 的执行范围是离线数据构建。Qwen API 调用数、额外安装依赖数及训练模型数均为 0。唯一复用的案例输入是本地静态案例清单。Liu Final Test 内容未读，已有实验结果未改动。

## 文件与训练输入

| 文件 | 说明 |
| --- | --- |
| `data/pilot/fact_cards.jsonl` | 结构化人物事实及正常新增附注 |
| `data/pilot/profiles.jsonl` | 每人的 Ground Truth、语义核验和原稿定位 |
| `data/pilot/html/{clean,benign_addition,id,ci_id}/` | 各 20 份文档 |
| `data/pilot/samples.jsonl` | 版本、原稿分组、字符跨度、固定案例 ID 和 SHA-256 |
| `data/pilot/candidates.jsonl` | 候选跨度、证据和上下文、监督、现有 22 个特征以及提取器诊断 |
| `data/pilot/features.csv` | 连接键 `candidate_id` 以及 22 个数值列。空单元格为缺失值 |
| `reports/reference_mentions.jsonl` | 逐机构、逐版本、逐提及的精确、部分或漏提记录 |
| `reports/unresolved_boundaries.jsonl` | 无法可靠标注边界的候选，本轮 0 条 |

Feature-only 从 CSV 读取 22 列。Text-only 与 Hybrid 共用 `text_input` 的 `preceding`、`evidence`、`following`，保持相同字段顺序、切分与截断方式。Hybrid 额外读取同一候选的 22 列。候选 ID 只作连接键。诊断字段、条件、来源、参考角色、目标值、歧义标记及插入跨度用于审计或监督。后续拆分按 `profile_id` 分组，保证四个版本位于同一集合。跨人轮换的新增机构也应在拆分内重新分配，或按实体池审计跨集合重叠。

## 复现

从项目根目录使用 PyCharm 配置的 XWstudy Python 3.10+。首次编制时可加 `--cards-only` 生成供写作使用的事实卡。已保存的 `html/clean` 是复建的输入。

```bash
PYTHONDONTWRITEBYTECODE=1 python training_dataset/scripts/build_pilot.py
```

## 正式训练数据

正式数据保存在 `data/formal/training` 和 `data/formal/validation`，分别包含 160 和 40 份独立原稿。每个集合内有四条件 HTML、事实卡、标签、候选、22 列特征和共用文本输入。逐批编写的来源文件在 `scripts/batches`。历史 Pilot 依然可用原有命令复现。

从项目根目录复建正式集，使用已配置的 XWstudy 解释器。

```bash
PYTHONDONTWRITEBYTECODE=1 ~/anaconda3/envs/XWstudy/bin/python training_dataset/scripts/build_formal.py
```

正式训练和推理统一调用 `feature_engineering.v2.encode_features.calculate_features(html)`。使用 `text_inputs.jsonl` 为 Text-only 和 Hybrid 提供同一组 `preceding`、`evidence` 和 `following`。数值矩阵和文本输入以 `candidate_id` 连接。以 `targets.jsonl` 提供监督。

[正式数据中文报告](reports/formal/report_zh.md) · [完整统计与版本指纹](reports/formal/audit.json)

## Training Dataset V2

V2 重新编写 200 份独立原稿，正式数据保存在 `data/formal_v2/{training,validation}`，与早期的 `data/pilot` 和 `data/formal` 分开。Text-only 和 Hybrid 共用按候选实际跨度标记的全文输入。数值特征仍通过同一个 `feature_engineering.v2.encode_features.calculate_features(html)` 入口生成。

[中文质量报告及轻量诊断](reports/formal_v2/report_zh.md) · [复现命令](reports/formal_v2/README.md)
