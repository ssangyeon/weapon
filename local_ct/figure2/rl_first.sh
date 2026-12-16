#!/usr/bin/env bash
# Additional Character evaluation, under the shared pipeline lock owned by the supervisor.
set -euo pipefail
umask 077
source "$(dirname "$0")/../env.sh"
unset OPENAI_API_KEY HF_TOKEN HUGGING_FACE_HUB_TOKEN TINKER_API_KEY ANTHROPIC_API_KEY CT_ALLOW_BILLING
unset VLLM_ENABLE_V1_MULTIPROCESSING PYTORCH_ALLOC_CONF PYTHONOPTIMIZE
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1
export NLTK_DATA="$PWD/cache/nltk" MPLCONFIGDIR="$PWD/cache/matplotlib" CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn F2_EAGER=1 F2_SEQS=160
root=results/figure2/rl32
mkdir -p "$root" logs
exec {eval_lock}>>"$root/run.lock"
flock -n "$eval_lock"
if [[ "$#" == 0 ]]; then
    "$DATA_PY" -B -m local_ct.figure2.rl "$root"
    "$DATA_PY" -B -m local_ct.figure2.score "$root"
    exit 0
fi
[[ "$#" == 3 && "$1" == --allow-paid && "$2" =~ ^[a-f0-9]{64}$ && "$3" =~ ^[0-9]+$ ]]
parent="$2"
[[ "/proc/$$/fd/$3" -ef runtime/pipeline.lock ]]
flock -n "$3"
[[ "$(cat runtime/ct-rl-5104/run.exit)" == 0 ]]
"$DATA_PY" -B -m local_ct.figure2.rl "$root" --parent-sha "$parent"
date
if [[ ! -s "$root/metrics.jsonl" || ! -s "$root/usage.json" ]]; then
    # Verify local credential availability before occupying the devices. No request.
    CT_API_STAGE=figure2 CT_ALLOW_BILLING=1 "$DATA_PY" -B -c 'from local_ct import provider; provider.require_key()'
    scratch=$(mktemp -d "${TMPDIR:-/tmp}/f2rl-XXXXXXXX")
    [[ -O "$scratch" && ! -L "$scratch" && "$scratch" == "${TMPDIR:-/tmp}"/f2rl-???????? ]]
    merged="$scratch/rl"
    trap 'rm -rf -- "$scratch"' EXIT
    CUDA_VISIBLE_DEVICES=0 "$TRAIN_PY" -B -u -m local_ct.figure2.rl "$root" --merge "$merged" --parent-sha "$parent"
    "$DATA_PY" -B -m local_ct.figure2.rl "$root" --verify "$merged" --parent-sha "$parent"
    if [[ -f "$root/generation.failed" ]];then mv "$root/generation.failed" "$root/generation.failed.$(date +%s)";fi
    pids=()
    for rank in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES="$rank" "$TRAIN_PY" -B -u -m local_ct.figure2.generate "$root" rl "$rank" "$merged" >>"logs/f2rl-$rank.log" 2>&1 &
        pids+=("$!")
    done
    # Only this scorer may submit usable final answers from panels a-d.
    CT_API_STAGE=figure2 CT_ALLOW_BILLING=1 "$DATA_PY" -B -u -m local_ct.figure2.score "$root" --allow-paid >>logs/f2rl-score.log 2>&1 &
    scorer=$!
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1;done
    if [[ "$failed" == 1 ]];then touch "$root/generation.failed";fi
    wait "$scorer"
    [[ "$failed" == 0 && -s "$root/metrics.jsonl" && -s "$root/usage.json" ]]
fi
mkdir -p "$root/figures"
export PYTHONPATH="$CT_ROOT/runtime/f2-report-tools:$PYTHONPATH"
"$DATA_PY" -B -m local_ct.figure2.audit "$root"
"$DATA_PY" -B -m local_ct.figure2.four --prior results/figure2/b28/metrics.jsonl \
   --sft results/figure2/sft32/metrics.jsonl --rl "$root/metrics.jsonl" --out "$root/figures"
date
