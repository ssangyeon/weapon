#!/usr/bin/env bash
# Local vLLM, only the original GPT-OSS-20B. No trainer or Anthropic credentials.
set -euo pipefail
source local_ct/env.sh
pidfile="$CT_ROOT/runtime/parallel-sft-sol/terra/qa-review/expand/teacher-$(hostname).pid"
unset ANTHROPIC_API_KEY TINKER_API_KEY OPENAI_API_KEY HF_TOKEN PYTORCH_ALLOC_CONF
export HF_HUB_OFFLINE=1
owner() {
  [[ -f "$pidfile" ]] || return 1
  read -r pid started <"$pidfile"
  [[ "$pid" =~ ^[0-9]+$ && "$pid" -gt 1 && -O "/proc/$pid" ]] || return 1
  [[ "$started" =~ ^[0-9]+$ && "$(awk '{print $22}' "/proc/$pid/stat")" == "$started" && "$(ps -o pgid= -p "$pid" | tr -d ' ')" == "$pid" ]]
}
stop() {
  if owner; then
    kill -TERM -- "-$pid" || true
    for j in {1..80}; do if ! kill -0 -- "-$pid" 2>/dev/null; then break; fi; sleep 1; done
    if kill -0 -- "-$pid" 2>/dev/null; then echo "Teacher shutdown pending for $pid";return 1;fi
    unlink "$pidfile"
  fi
}
case "${1:-}" in
 start)
   if owner; then echo 'Teacher already running' >&2; exit 1;fi
   if curl -s --max-time 1 http://127.0.0.1:8027/health >/dev/null;then echo 'Port 8027 in use' >&2;exit 1;fi
   flags=()
   if [[ "${CT_TEACHER_EAGER:-0}" == 1 ]]; then flags+=(--enforce-eager);fi
   setsid "$TRAIN_PY" -m vllm.entrypoints.cli.main serve "$CT_MODEL" \
     --host 127.0.0.1 --port 8027 --served-model-name openai/gpt-oss-20b \
     --generation-config vllm --max-model-len 32768 --tensor-parallel-size 1 \
     --data-parallel-size "${CT_TEACHER_GPUS:-4}" --api-server-count 1 --dtype bfloat16 \
     --gpu-memory-utilization "${CT_TEACHER_MEMORY:-0.88}" --enable-prefix-caching \
     --max-num-seqs 256 --max-num-batched-tokens 16384 --disable-log-requests "${flags[@]}" \
     >runtime/parallel-sft-sol/terra/qa-review/expand/teacher.log 2>&1 </dev/null &
   pid=$!; echo "$pid $(awk '{print $22}' "/proc/$pid/stat")" > "$pidfile"
   trap 'stop' INT TERM
   for j in {1..600};do
     if [[ -s runtime/sdf-live/finished.json && ! -s "results/documents/training/$CT_ARM/resume_meta.json" ]];then stop; exit 75;fi
     if ! kill -0 "$pid" 2>/dev/null;then tail -25 runtime/parallel-sft-sol/terra/qa-review/expand/teacher.log;exit 1;fi
     if curl -sf --max-time 2 http://127.0.0.1:8027/health >/dev/null;then echo "Teacher ready ($pid)";exit 0;fi
     sleep 2
   done
   stop;exit 1;;
 stop) stop;;
 *) echo 'Usage: bash local_ct/teacher.sh start|stop'; exit 2;;
esac
