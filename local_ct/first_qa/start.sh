#!/usr/bin/env bash
# Run at the repo root. Does not submit any new Batch jobs or start training.
set -euo pipefail
umask 077
source runtime/parallel-sft-sol/terra/env.sh
T="$W/terra/qa-review/expand"
L="$T/live-first"
export PYTHONPATH="$PYTHONPATH:$T:$T/.." PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
unset OPENAI_API_KEY CT_ALLOW_BILLING ANTHROPIC_API_KEY TINKER_API_KEY HF_TOKEN
mkdir -p "$L"
exec 6>>"$T/runner.lock"
flock -n 6 || { echo "Prior runner still active"; exit 2; }
exec 7>>"$T/pipeline.lock"
flock -n 7 || exit 2
exec 8>>"$T/full-answer.lock"
flock -n 8 || exit 2
check_config
if [[ -f "$L/stop-repeats.json" ]];then
    echo 'Frozen after repeated rejections. No paid calls.'
    if [[ -s "$L/qualified-proof.json" ]];then
        "$DATA_PY" -B -m local_ct.first_qa.audit
    else
        "$DATA_PY" -B -m local_ct.first_qa.qualified
    fi
    exit 0
fi
if [[ "${1:-}" != --allow-paid ]]; then
    "$DATA_PY" -B -m local_ct.first_qa.recover --check
    if [[ -s "$L/recovered.json" ]];then "$DATA_PY" -B -m local_ct.first_qa.run;fi
    exit 0
fi
trap 'rc=$?; echo "$rc" >"$L/exit.tmp"; mv "$L/exit.tmp" "$L/exit"' EXIT
if [[ -f "$L/exit" ]]; then mv "$L/exit" "$L/previous.exit"; fi
if [[ -e "$L/verified.json" || -e "$L/qualified-proof.json" ]]; then echo 'Already verified';exit 0;fi
status() {
    "$DATA_PY" -B -c 'from stages import status; import sys;status(sys.argv[1],target=2052,detail="live-first/progress.json")' "$1"
}
status recovering_cancelled
while [[ ! -s "$L/recovered.json" ]];do
    if flock -n "$L/recover.lock" true;then
        "$DATA_PY" -B -u -m local_ct.first_qa.recover >>"$L/recovery.log" 2>&1
    else sleep 5;fi
done
status terra_first_accepted
if [[ ! -s "$L/accepted.jsonl" && ! -s "$L/incomplete.json" ]]; then
  CT_ALLOW_BILLING=1 "$DATA_PY" -B -u -m local_ct.first_qa.run --allow-paid --workers "${QA_WORKERS:-48}"
fi
status verifying_first_accepted
if [[ -s "$L/incomplete.json" ]];then
    "$DATA_PY" -B -u -m local_ct.first_qa.qualified
    test -s "$L/qualified-proof.json"
else
    "$DATA_PY" -B -u -m local_ct.first_qa.run --finish
    test -s "$L/verified.json"
fi
echo "Finished $(date)"

