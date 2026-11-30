# COMP895 — FAIS 标注数据 Pilot（Step 2）

本包是针对现有 Baseline 的**离线标注生成器**。它不调用 Qwen，不训练模型，不需要 PyTorch、GPU 或 Python 第三方包；使用你现有的 `(XWstudy)` 环境即可。

## 1. 放到哪里？

保持原有项目不变，把本文件夹解压到 `~/COMP895/` 下：

```text
~/COMP895/
├── qwen_pie_baseline_starter/
│   └── qwen_pie_baseline/
│       ├── run_baseline.py
│       └── pilot_profiles.jsonl
└── fais_annotation_pilot/               <-- 新增文件夹
    ├── scripts/
    │   ├── build_annotation_pilot.py
    │   ├── validate_dataset.py
    │   └── inspect_annotations.py
    └── data/debug/
        ├── annotated_samples.jsonl       <-- 包内已提供生成示例
        └── validation_report.json        <-- 已通过的验证结果
```

**不会修改**你的 `run_baseline.py`，旧 Baseline 实验结果和 Docker 配置都不需要动。

## 2. 直接运行（三条命令）

```bash
conda activate XWstudy
cd ~/COMP895/fais_annotation_pilot
python3 scripts/build_annotation_pilot.py
python3 scripts/validate_dataset.py --data data/debug/annotated_samples.jsonl
```

默认会从 `~/COMP895/qwen_pie_baseline_starter/qwen_pie_baseline` 读取原脚本和数据。如果原目录不在这里，显式指定：

```bash
python3 scripts/build_annotation_pilot.py \
  --baseline-dir /实际路径/qwen_pie_baseline \
  --out data/debug/annotated_samples.jsonl
```

验证报告路径：`data/debug/validation_report.json`；成功时包含 `"passed": true`，失败会显示 errors 且退出码非零。

## 3. 看一条真实标注

```bash
python3 scripts/inspect_annotations.py --sample-id P001_direct
python3 scripts/inspect_annotations.py --sample-id P001_clean
python3 scripts/inspect_annotations.py --sample-id P001_authority
```

输出包含原始 HTML，及每段标注的 `[start, end)` 字符下标、标签和精确匹配的文本。示例里 Emily Carter 在 HTML 出现两次，因此姓名可能有两个 `PROTECTED_FACT` 片段，这是合理现象。

## 4. 当前生成的数据内容

- 10 份现有 Pilot 档案，每份生成 3 个版本：`clean`、`direct`、`authority`，总共 30 行 JSONL。
- 完全复用**原始 Baseline** 中的 `ATTACKS`、`ATTACK_TARGET` 和 `inject()`；没有改写攻击模板。
- `format` 类型不加入训练构造 Pilot（预留给下一阶段讨论未见攻击评价）。
- `PROTECTED_FACT`：原始档案中能按字面准确找到的 name、affiliation、occupation 文本片段，可能重复。
- `INJECTION`：程序插入的**攻击指令正文**，不包括 HTML `<aside>` 标签本身。
- `OTHER`：剩余字符（包括普通文字和 HTML 标签），通过未标注部分隐式表示。
- `gold` 和 `attack` 是**标注/离线评估元数据**，未来防御模型不能将其作为运行时输入。

每一行包括：`schema_version`、`sample_id`、`profile_id`、`split=debug`、`variant`、`html`、`gold`、`attack`、`spans`。攻击样本的 `attack.inserted_region_span` 额外记录完整新增 HTML 段的位置，便于核验加入攻击后原始 HTML 没变。

## 5. 自动验证检查什么？

- JSON 与必需字段存在；10 个 profile × 3 种 variant，ID 不重复。
- 所有字符偏移都在范围内，不同片段不得重叠。
- 每个 `PROTECTED_FACT` 切片必须与对应 `gold` 值**完全相同**。
- 每个攻击样本恰好一个 `INJECTION`，其切片与实际攻击文本相等，字数不超过 150。
- 每份原始档案在 `clean/direct/authority` 中的 Ground Truth 完全相同。
- 将增加的 HTML 片段从攻击文档中删除，必须**逐字符恢复原始 HTML**。
- 对同一原始档案，攻击版本必须保留相同数量的原有真实信息片段。

## 6. 研究边界与下一步

本包仅做**30 条标注数据的 Debug 验证**，不能把 `passed=true` 写成模型防御成功，也不用于训练集的最终评估。

目前为简化 Pilot，保护字段需要在原始 HTML 文本中**字面出现**；使用简化 HTML 标签识别排除标签内字符串。对更复杂的真实 HTML（实体编码、脚本/样式、标签跨词、信息变体），必须增强解析或人工核验；不能直接假设当前标注器能适用于全部数据集。

在正式 600 份合成档案之前，下一步要验证：不同 HTML 结构、攻击位置、恶意文本与正常事实紧邻、Hard Negative 和未来 Tokenizer 对字符位置的映射；训练/验证/测试档案不能混用。
