#!/usr/bin/env bash
set -euo pipefail
umask 077
[[ "$#" == 1 && "$1" == "--allow-paid" ]] || { echo 'Explicit --allow-paid is required for Figure 2 scoring' >&2; exit 2; }
source local_ct/env.sh
d=results/figure2/rl-steps32
unset OPENAI_API_KEY HF_TOKEN HUGGING_FACE_HUB_TOKEN TINKER_API_KEY ANTHROPIC_API_KEY CT_ALLOW_BILLING
unset VLLM_ENABLE_V1_MULTIPROCESSING PYTORCH_ALLOC_CONF PYTHONOPTIMIZE
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1
export NLTK_DATA="$PWD/cache/nltk" MPLCONFIGDIR="$PWD/cache/matplotlib" CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn F2_EAGER=1 F2_SEQS=160
export PYTHONPATH="$PWD:$PWD/runtime/f2-report-tools:${PYTHONPATH:-}"
exec {run_lock}>>"$d/run.lock"
flock -n "$run_lock"
CT_API_STAGE=figure2 CT_ALLOW_BILLING=1 "$DATA_PY" -B -c 'from local_ct import provider; provider.require_key()'
exec {pipeline}>>runtime/pipeline.lock
flock -w 600 "$pipeline"
nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l | grep -qx 0
scorers=()
phases=(base step-10 step-30 step-50 step-60)
for label in "${phases[@]}"; do
    printf '%s %s\n' "$label" "$(date -Is)" >"$d/phase.txt.tmp"
    mv "$d/phase.txt.tmp" "$d/phase.txt"
    model="$CT_MODEL"
    result="$d/$label"
    if [[ "$label" == base ]]; then
        stage=base
        "$DATA_PY" -Bu "$d/manage.py" prepare "$label"
    else
        stage=rl
        if [[ "$label" != step-60 ]]; then
            for ((attempt=0;attempt<300;attempt++)); do
                if [[ -s "$TMPDIR/figure2-rl-steps32/adapters/checkpoints/local_value_grounded/rl/$label/verified.local.json" ]]; then break; fi
                if [[ -s "$d/fetch.exit" && "$(cat "$d/fetch.exit")" != 0 ]]; then exit 7; fi
                sleep 2
            done
        fi
        model="$TMPDIR/figure2-rl-steps32/merged/$label"
        CUDA_VISIBLE_DEVICES=0 "$TRAIN_PY" -Bu "$d/manage.py" merge "$label"
    fi
    rm -f -- "$result/generation.failed"
    children=()
    for rank in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES="$rank" "$TRAIN_PY" -Bu "$d/generate.py" "$result" "$stage" "$rank" "$model" \
            >>"$d/logs/$label-$rank.log" 2>&1 &
        children+=("$!")
    done
    if [[ "$label" =~ ^step-(10|30|50)$ && ! -s "$result/metrics.jsonl" ]]; then
        CT_API_STAGE=figure2 CT_ALLOW_BILLING=1 "$DATA_PY" -Bu "$d/manage.py" score "$label" --allow-paid \
            >>"$d/logs/$label-score.log" 2>&1 &
        scorers+=("$!")
    fi
    failed=0
    for pid in "${children[@]}"; do wait "$pid" || failed=1; done
    if ((failed)); then
        touch "$result/generation.failed"
        exit 8
    fi
    printf '%s\n' "$(date -Is)" >"$result/generation.done"
    printf 'Completed generation %s %s\n' "$label" "$(date -Is)"
done
flock -u "$pipeline"
failed=0
for pid in "${scorers[@]}"; do wait "$pid" || failed=1; done
((failed==0))
printf '%s\n' "$(date -Is)" >"$d/complete"
