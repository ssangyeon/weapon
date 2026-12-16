#!/usr/bin/env bash
# Wait for the final adapter, run two replicas per model and grade streamingly.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
umask 077
cd "$CT_ROOT"
unset OPENAI_API_KEY HF_TOKEN HUGGING_FACE_HUB_TOKEN TINKER_API_KEY ANTHROPIC_API_KEY CT_ALLOW_BILLING
export NLTK_DATA="$PWD/cache/nltk" MPLCONFIGDIR="$PWD/cache/matplotlib" CT_API_STAGE=figure2
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_XET=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
unset PYTORCH_ALLOC_CONF
root=results/figure2/b28
adapter=results/documents/training/local_value_grounded
mkdir -p "$root" logs
exec 7>"$root/run.lock"
flock -n 7 || { echo "Figure 2 already active"; exit 2; }
if [[ ! -s "$root/inputs.json" ]];then
    "$DATA_PY" -m local_ct.figure2.prepare "$root"
fi
if [[ "${1:-}" != --allow-paid ]];then
    "$DATA_PY" -m local_ct.figure2.score "$root"
    exit 0
fi
echo "Waiting for completed SDF. No training stages will be started."
while [[ ! -s "$adapter/resume_meta.json" ]]; do
    if [[ -f logs/sol-sdf-b28.exit ]];then
        echo "Missing final adapter"; exit 1
    fi
    sleep 3
done
exec 8>runtime/pipeline.lock
flock 8
"$DATA_PY" -c 'from local_ct.figure2.merge import validate; from pathlib import Path;import sys;print("Verified",validate(Path(sys.argv[1]))[1])' "$root"
if [[ -e "$root/generation.failed" ]]; then
    mv "$root/generation.failed" "$root/generation.failed.previous"
fi
echo "Launch $(date)"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/f2-XXXXXXXX")
echo "$scratch" > "$root/temporary"
merged="$scratch/sdf"
worker() {
    local stage=$1 rank=$2 gpu=$3 weights=$4
    CUDA_VISIBLE_DEVICES="$gpu" "$TRAIN_PY" -m local_ct.figure2.generate "$root" "$stage" "$rank" "$weights" \
       >>"logs/f2-$stage-$rank.log" 2>&1
}
CT_ALLOW_BILLING=1 CUDA_VISIBLE_DEVICES="" "$DATA_PY" -m local_ct.figure2.score "$root" --allow-paid \
    >>logs/f2-score.log 2>&1 & scorer=$!
worker base 0 0 "$CT_MODEL" & b0=$!
worker base 1 1 "$CT_MODEL" & b1=$!
sdf() {
    CUDA_VISIBLE_DEVICES=2 "$TRAIN_PY" -m local_ct.figure2.merge "$root" "$merged" >>logs/f2-merge.log 2>&1 || return 1
    worker sdf 0 2 "$merged" & s0=$!
    worker sdf 1 3 "$merged" & s1=$!
    local failed=0
    wait "$s0" || failed=1
    wait "$s1" || failed=1
    return "$failed"
}
sdf & s=$!
failed=0
for pid in "$b0" "$b1" "$s"; do
    wait "$pid" || failed=1
done
if [[ "$failed" == 1 ]];then
    touch "$root/generation.failed"
    echo "A generation worker failed"
fi
wait "$scorer" || { echo "Check the Figure 2 scorer logs"; exit 1; }
[[ "$failed" == 0 ]] || exit 1
"$DATA_PY" -m local_ct.figure2.report --input "$root/metrics.jsonl" --out "$root/figures"
"$DATA_PY" -c 'import pathlib,shutil,sys; p=pathlib.Path(sys.argv[1]);assert p.name.startswith("f2-") and not p.is_symlink() and (p/"sdf/origin.json").is_file();shutil.rmtree(p)' "$scratch"
echo "Figure 2 completed $(date)"
