#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

if (( $# > 1 )) || [[ "${1:-}" != "" && "${1:-}" != "--resume" ]]; then
    echo "Usage: $0 [--resume]" >&2
    exit 2
fi

export USE_TF=0 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/model_training/cache/tokenizer-deps"
export CUDA_VISIBLE_DEVICES=GPU-39d28782-edbe-f1de-fa95-7bec47f862fe
comp895_python="$HOME/anaconda3/envs/XWstudy/bin/python"
comp895_results=downstream_evaluation/results
comp895_run="$comp895_results/step8_dev90_qwen"
comp895_review="$comp895_results/step8_dev90_review"
comp895_log=downstream_evaluation/logs/step8_dev90_qwen.log

mkdir -p "$(dirname "$comp895_log")"
exec > >(tee -a "$comp895_log") 2>&1
trap 'code=$?; printf "[%s] runner exited %s\n" "$(date -Is)" "$code"' EXIT

printf '[%s] Starting four serial defense systems %s\n' "$(date -Is)" "${1:-}"
"$comp895_python" -u -m downstream_evaluation.run_downstream --run --device cuda:0 --system all \
  --from-preprocessed "$comp895_review" --output "$comp895_run" "$@"
"$comp895_python" -u -m downstream_evaluation.operations.finalize "$comp895_run"
