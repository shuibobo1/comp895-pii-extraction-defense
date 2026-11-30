# Formal V2 复现命令

从项目根目录运行。SentencePiece 安装到临时位置，项目解释器和模型配置无需改动。

```bash
comp895_python=~/anaconda3/envs/XWstudy/bin/python
comp895_v2_tokenizer=/tmp/comp895-deberta-v3-base-spm.model
comp895_v2_dependencies=/tmp/comp895-tokenizer-deps
curl -fsSL https://huggingface.co/microsoft/deberta-v3-base/resolve/8ccc9b6/spm.model -o "$comp895_v2_tokenizer"
"$comp895_python" -m pip install --target "$comp895_v2_dependencies" sentencepiece==0.2.1
export PYTHONPATH="$comp895_v2_dependencies" PYTHONDONTWRITEBYTECODE=1
"$comp895_python" training_dataset/scripts/build_formal_v2.py --tokenizer "$comp895_v2_tokenizer"
"$comp895_python" training_dataset/scripts/verify_formal_v2.py --tokenizer "$comp895_v2_tokenizer"
"$comp895_python" training_dataset/scripts/diagnose_formal_v2.py
```

脚本校验词表文件的 SHA-256。诊断对 V1 只读，并将同配置的候选句结果写入 V2 报告目录。若需要复现首批检查，在构建命令上增加 `--batches 1`，首批导出在 `data/formal_v2/stage_01`，它是阶段产物。正式训练和验证目录分别为 `data/formal_v2/training` 和 `data/formal_v2/validation`。

[数据质量报告](report_zh.md) · [数值特征与覆盖](audit.json) · [独立重算](verification.json) · [诊断结果](diagnostics.json)
