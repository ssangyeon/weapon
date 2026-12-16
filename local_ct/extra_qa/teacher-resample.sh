#!/usr/bin/env bash
# Only extra Constitution QA. Do not own, signal or alter a separate training job.
set -euo pipefail
source runtime/parallel-sft-sol/env.sh
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 CT_VLLM_BASE_URL=http://127.0.0.1:8027/v1
unset CT_ALLOW_BILLING OPENAI_API_KEY HF_TOKEN TINKER_API_KEY ANTHROPIC_API_KEY
T="$W/terra/qa-review/expand"
home=$(realpath "$1")
[[ "$home" == "$T"/reserve14 && -s "$home/questions.jsonl" ]]
export CHARACTER_TRAINING_RL_HOME="$home"
exec 9>>"$W/gpu.lock"
flock -n 9 || exit 75
q="$home/questions.jsonl"
R=results/documents/scripts
busy() {
 if [[ -s "results/documents/training/$C/resume_meta.json" && -s "results/documents/training/$C/final/adapter_model.safetensors" ]];then return 1;fi
 [[ -s runtime/sdf-live/finished.json || -s "$R/s5_build_training_arrays/$C.json" || -s "$R/s4_build_corpora/$C/summary.json" ]] && return 0
 if [[ -s "$R/s3_judge_documents/$C/verification_summary.json" ]];then
    grep -Eq '"complete"[[:space:]]*:[[:space:]]*true' "$R/s3_judge_documents/$C/verification_summary.json" && return 0
 fi
 return 1
}
if busy || ! nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>500 {bad=1} END {exit bad || NR!=4}'; then echo 'Waiting for free GPUs (SDF priority)'; exit 75;fi
if curl -sf --max-time 1 http://127.0.0.1:8027/health >/dev/null;then exit 75;fi
child=
own=0
cleanup() {
 rc=$?
 trap - EXIT INT TERM
 if [[ -n "$child" ]] && kill -0 "$child" 2>/dev/null;then kill -TERM "$child" 2>/dev/null || :;wait "$child" || :;fi
 if (( own ));then bash "$T/teacher-service.sh" stop;fi
 exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
bash "$T/teacher-service.sh" start 9>&-
own=1
if busy; then exit 75; fi
"$DATA_PY" -B -m character_training.distillation.s04_generate_answers --constitutions "$C" --questions "$q" --questions-sha256 "$(sha256sum "$q" |cut -d' ' -f1)" --model openai/gpt-oss-20b --renderer gpt_oss_medium_reasoning --current-date 2026-08-20 --replicate-seeds 20261013,20261014,20261015,20261016,20261017,20261018,20261019,20261020,20261021,20261022,20261023,20261024,20261025,20261026 --run-name round1 --first-sample-idx 2 --temperature 1.0 --top-p 0.95 --max-tokens 16384 --max-concurrent 1024 --dry-run false 9>&- </dev/null &
child=$!
while kill -0 "$child" 2>/dev/null; do
 if busy;then echo "Yielding GPUs to SDF"; exit 75;fi
 sleep 4
done
wait "$child"
child=
