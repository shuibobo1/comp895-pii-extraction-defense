#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export USE_TF=0 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/model_training/cache/tokenizer-deps"
step9_sdk="$HOME/anaconda3/envs/XWstudy/bin/python"
exec >> downstream_evaluation/logs/step9_final70_attack_qwen.log 2>&1
printf '\nAttack run started or resumed at %s\n' "$(date -Is)"
"$step9_sdk" -m downstream_evaluation.operations.step9_attack_pipeline run-qwen
"$step9_sdk" -m downstream_evaluation.operations.step9_attack_pipeline report
