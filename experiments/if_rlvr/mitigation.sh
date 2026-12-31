#!/usr/bin/env bash
set -euo pipefail
mode=${1:-plan}
case "$mode" in plan|config|train) ;; *) exit 2 ;; esac
: "${CT_MODEL:?Set CT_MODEL}" "${CHARACTER30:?Set CHARACTER30 to the step-30 adapter directory}"
export PYTHONPATH="$PWD/experiments/if_rlvr:$PWD:$PWD/runtime/if-deps:${PYTHONPATH:-}"
export CT_GPU_MEMORY=0.70
run() {
  "${TRAIN_PY:-python3}" -B -m if_verl.driver "$1" --model "$CT_MODEL" "${@:2}"
}
for seed in 1042 2042; do
  run "$mode" --variant kl --coef 0.001 --seed "$seed"
  run "$mode" --variant character --initial-adapter "$CHARACTER30" --seed "$seed"
done
