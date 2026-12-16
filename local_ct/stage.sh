#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
stage=${1:?sdf, sft, rl, or smoke}
arm=${2:-$CT_ARM}
export CT_ARM="$arm"
case "$arm" in local_assigned|local_value_grounded|assigned_rules|value_grounded_rules) ;; *) echo "Unknown arm $arm" >&2; exit 2;; esac
case "$stage" in
  sdf|sft)
    "$DATA_PY" -m local_ct.prepare "$stage" --arm "$arm"
    "$DATA_PY" -m local_ct.train_publish "$stage" "$arm"
    ;;
  smoke)
    "$DATA_PY" -m local_ct.prepare smoke
    out=$(mktemp -d "$CT_ROOT/cache/bench-XXXXXXXX")
    echo "Smoke output $out"
    "$TRAIN_PY" -m torch.distributed.run --standalone --nproc-per-node=4 -m local_ct.train smoke --test-out "$out"
    ;;
  rl)
    if [[ "${3:-}" != --allow-paid ]]; then
        "$TRAIN_PY" local_ct/verl_agent/driver.py --mode prepare
    else
        "$TRAIN_PY" -m unittest -q local_ct.test_isolation
        target="results/constitution_rl/verl/$arm"
        actor="$target/checkpoints/global_step_60/actor"
        if [[ ! -f "$target/checkpoints/latest_checkpointed_iteration.txt" || "$(cat "$target/checkpoints/latest_checkpointed_iteration.txt")" != 60 ]]; then
            "$TRAIN_PY" local_ct/verl_agent/driver.py --mode train --allow-paid
        fi
        if [[ ! -f "$target/final/export.json" ]]; then
            "$TRAIN_PY" -m local_ct.export --actor "$actor" --reference "results/distillation/training/$arm/final" --out "$target/final"
        fi
        cp "$target/final/export.json" "$target/complete.tmp"
        mv "$target/complete.tmp" "$target/complete.json"
    fi
    ;;
  *) exit 2;;
esac
