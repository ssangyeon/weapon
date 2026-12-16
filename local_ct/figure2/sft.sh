#!/usr/bin/env bash
# Evaluate only the verified SFT final. Original predictions and scores stay read-only.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
umask 077
unset OPENAI_API_KEY HF_TOKEN HUGGING_FACE_HUB_TOKEN TINKER_API_KEY ANTHROPIC_API_KEY CT_ALLOW_BILLING PYTORCH_ALLOC_CONF PYTHONOPTIMIZE
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_XET=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export NLTK_DATA="$PWD/cache/nltk" MPLCONFIGDIR="$PWD/cache/matplotlib" CT_API_STAGE=figure2
export F2_SEQS=${F2_SEQS:-160} F2_EAGER=${F2_EAGER:-1}
root=results/figure2/sft32
mkdir -p "$root" logs
exec 7>>"$root/run.lock"
flock -n 7
if [[ "${1:-}" != --allow-paid ]]; then
    "$DATA_PY" -m local_ct.figure2.sft "$root"
    "$DATA_PY" -m local_ct.figure2.score "$root"
    exit 0
fi
exec 8>>runtime/pipeline.lock
flock -n 8
date
if [[ -s "$root/temporary" ]];then read -r scratch < "$root/temporary";else
    scratch=$(mktemp -d "${TMPDIR:-/tmp}/f2sft-XXXXXXXX")
    echo "$scratch" > "$root/temporary"
fi
[[ "$scratch" == "${TMPDIR:-/tmp}"/f2sft-???????? && -O "$scratch" && ! -L "$scratch" ]]
merged="$scratch/sft"
CUDA_VISIBLE_DEVICES=0 "$TRAIN_PY" -u -m local_ct.figure2.sft "$root" --merge "$merged"
if [[ -f "$root/generation.failed" ]];then mv "$root/generation.failed" "$root/generation.failed.prev";fi
pids=()
for rank in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES="$rank" "$TRAIN_PY" -u -m local_ct.figure2.generate "$root" sft "$rank" "$merged" >>"logs/f2sft-$rank.log" 2>&1 &
    pids+=("$!")
done
CT_ALLOW_BILLING=1 CUDA_VISIBLE_DEVICES="" "$DATA_PY" -u -m local_ct.figure2.score "$root" --allow-paid >>logs/f2sft-score.log 2>&1 &
scorer=$!
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1;done
if [[ "$failed" == 1 ]];then touch "$root/generation.failed";fi
wait "$scorer"
[[ "$failed" == 0 && -s "$root/metrics.jsonl" ]]
echo "SFT evaluation complete"
date
