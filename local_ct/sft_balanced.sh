#!/usr/bin/env bash
# Run from the repository root. The private SFT mixture must already be present.
set -euo pipefail
umask 077
case "${1:---check}" in
    --train|--check) mode="${1:---check}" ;;
    *) echo "Usage: bash local_ct/sft_balanced.sh [--check|--train]" >&2; exit 2 ;;
esac
source local_ct/env.sh
export CT_ARM=local_value_grounded HF_HUB_DISABLE_XET=1 PYTHONDONTWRITEBYTECODE=1
unset OPENAI_API_KEY ANTHROPIC_API_KEY TINKER_API_KEY CT_ALLOW_BILLING PYTHONOPTIMIZE
arm=$CT_ARM
root=runtime/parallel-sft-sol/terra/qa-review/expand/luna-balance150
mix="$root/results/distillation/scripts/s18_build_mix/$arm/$arm.jsonl"
out="results/distillation/training/$arm"
sdf="results/documents/training/$arm"
cache="cache/arrays/$arm/sft"
if [[ "$mode" == --train ]]; then
    exec 8>>runtime/pipeline.lock
    flock -n 8
    if [[ -e "$out" || -e "$cache" ]]; then
        echo "Existing run or arrays found. Fresh runs require a clean SFT workspace." >&2
        exit 1
    fi
    export CUDA_VISIBLE_DEVICES=0,1,2,3 CT_NO_RECOMPUTE_TOKENS=5632 CT_TOKEN_BUDGET=8192
    test "$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c B200)" = 4
    busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
    if [[ "$busy" =~ [0-9] ]]; then echo "GPUs occupied" >&2; exit 1; fi
fi

"$DATA_PY" -B - "$mix" "$sdf" "$arm" <<'PY'
from collections import Counter
from pathlib import Path
import sys
from local_ct.datasets_pub import read, require, rows, sha

mix, sdf = map(Path, sys.argv[1:3])
arm = sys.argv[3]
manifest = read(mix.parent / "manifest.json")
require(sha(mix) == manifest["output_sha256"][arm]
        == "6f3548ef2e24a01446f829078ff6a806c684024c7df1f3a28f08f033613841c4", "Different SFT mix")
require(sha(sdf / "final/adapter_model.safetensors")
        == "a71269296551edbcb6c5778edf41e9e6f16be02fbbf51465f47fdc4b9863d97c", "Different SDF adapter")
require(read(sdf / "resume_meta.json")["done"] == 1683
        and read(sdf / "final/adapter_config.json")["r"] == 32, "SDF run mismatch")
require((manifest["batch_size"], manifest["max_steps"], manifest["training_seed"]) == (16, 319, 20261004),
        "SFT plan mismatch")
counts = Counter(r["mix_component"] for r in rows(mix))
require(counts == {"treatment": 2052, "math_cd": 2052, "coding_cd": 1000}, "Unexpected components")
print("Verified SDF rank-32 adapter at step 1683 and 5,104 SFT examples")
PY
if [[ "$mode" == --check ]]; then exit 0; fi
HF_HUB_OFFLINE=1 "$DATA_PY" -B -u -m local_ct.prepare sft --arm "$arm" --file "$mix"
"$DATA_PY" -B - "$cache" "$mix" <<'PY'
from pathlib import Path
import sys
import numpy as np
from local_ct.datasets_pub import read, require, sha

cache, mix = map(Path, sys.argv[1:])
info = read(cache / "info.json")
require(info["stage"] == "sft" and not info["smoke"] and info["source"] == str(mix)
        and info["samples"] == 5104 and info["steps"] == 319 and info["batch_size"] == 16
        and info["save_steps"] == list(range(32, 319, 32)), "Different rendered training plan")
require(sha(cache / "tokens.bin") == info["arrays_sha256"], "Array checksum mismatch")
offsets = np.load(cache / "offsets.npy")
w = np.memmap(cache / "tokens.bin", np.int32, "r").reshape(-1, 3)[:, 2].view(np.float32)
require(len(offsets) == 5105 and offsets[0] == 0 and offsets[-1] == len(w) == info["tokens"] == 6438998
        and np.all((w == 0) | (w == 1)) and w.sum() == info["trained"] == 5551524
        and all(0 < w[a:b].sum() < b-a for a, b in zip(offsets, offsets[1:])), "Token mask mismatch")
PY
"$DATA_PY" -B -u -m local_ct.train_publish sft "$arm"
