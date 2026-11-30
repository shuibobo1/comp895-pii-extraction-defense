#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
run_id=${1:?Usage: bash model_training/launch_tmux.sh RUN_ID [--retry-failed]}
shift
if [[ ! "$run_id" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,80}$ ]]; then
    echo "Invalid run ID" >&2
    exit 2
fi
session="comp895-$run_id"
run_logs="$PWD/model_training/logs/$run_id"
mkdir -p "$run_logs"
log="$run_logs/console-$(date -u +%Y%m%dT%H%M%S.%NZ).log"
comp895_python="$HOME/anaconda3/envs/XWstudy/bin/python"
export CUDA_VISIBLE_DEVICES="${COMP895_TRAIN_GPU:-GPU-39d28782-edbe-f1de-fa95-7bec47f862fe}"
export PYTHONPATH="$PWD/model_training/cache/tokenizer-deps"
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export MPLBACKEND=Agg
env_args=("CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" "PYTHONPATH=$PYTHONPATH"
          "PYTHONDONTWRITEBYTECODE=1" "TOKENIZERS_PARALLELISM=false" "MPLBACKEND=Agg")
printf -v launch '%q ' env "${env_args[@]}" "$comp895_python" -u -m model_training.run_all --run-id "$run_id" "$@"
printf -v log_arg '%q' "$log"
tmux new-session -d -s "$session" -c "$PWD" "set -o pipefail; $launch 2>&1 | tee -a $log_arg"
printf 'Session %s\nLog %s\n' "$session" "$log"
