#!/usr/bin/env bash
set -euo pipefail
umask 077
source runtime/parallel-sft-sol/terra/env.sh
T="$W/terra/qa-review/expand"
export PYTHONPATH="$PYTHONPATH:$T:$T/.." PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
unset OPENAI_API_KEY CT_ALLOW_BILLING ANTHROPIC_API_KEY TINKER_API_KEY HF_TOKEN
D="$T/live-first/terra-resume"
mkdir -p "$D"
exec 9>>"$D/launch.lock"
flock -n 9 || exit 2
if [[ "${1:-}" == --allow-paid ]];then export CT_ALLOW_BILLING=1;fi
if [[ -s "$D/run.exit" ]];then mv "$D/run.exit" "$D/run.previous.exit";fi
trap 'rc=$?; echo "$rc" >"$D/run.tmp"; mv "$D/run.tmp" "$D/run.exit"' EXIT
"$DATA_PY" -B -u -m local_ct.first_qa.resume "$@"
