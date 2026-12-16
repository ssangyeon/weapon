#!/usr/bin/env bash
# Start a CPU-only publisher, independently from the training process.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
target=${1:?Usage: watch.sh sdf|sft|sft-sol|rl}
case "$target" in sdf|sft|sft-sol|rl) ;; *) exit 2;; esac
[[ "$CT_ARM" == local_value_grounded ]] || exit 2
mkdir -p logs runtime/dataset-release
if tmux -L ct20b-sol has-session -t '=datasets' 2>/dev/null; then
    printf '%s\n' 'Dataset publisher already running.'
    exit 0
fi
tmux -L ct20b-sol new-session -d -s datasets -c "$CT_ROOT" \
   "bash local_ct/datasets_pub/worker.sh $target >>logs/datasets.log 2>&1"

