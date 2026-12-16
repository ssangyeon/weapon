#!/usr/bin/env bash
# Four GPUs, no paid API. Leaves the test checkpoints in a private cache directory.
set -euo pipefail
source "$(dirname "$0")/env.sh"
unset ANTHROPIC_API_KEY TINKER_API_KEY OPENAI_API_KEY HF_TOKEN
export HF_HUB_OFFLINE=1
exec 8>runtime/pipeline.lock
flock -n 8 || { echo 'Another pipeline is running';exit 2; }
out=$(mktemp -d "$CT_ROOT/cache/integration-XXXXXXXX")
echo "Test artifacts in $out"
"$DATA_PY" -m local_ct.prepare smoke
"$TRAIN_PY" -m torch.distributed.run --standalone --nproc-per-node=4 -m local_ct.train smoke --test-out "$out"
"$TRAIN_PY" local_ct/verl_agent/driver.py --mode smoke --adapter "$out/sft/final" --output "$out/rl"
"$TRAIN_PY" -m local_ct.export --actor "$out/rl/checkpoints/global_step_1/actor" --reference "$out/sft/final" --out "$out/rl/final"
"$TRAIN_PY" -m local_ct.verify_update "$out/sft/final" "$out/rl/final" | tee "$out/verify.json"
