#!/usr/bin/env bash
set -euo pipefail
umask 077
source runtime/parallel-sft-sol/terra/env.sh
T="$W/terra/qa-review/expand"
export PYTHONPATH="$PYTHONPATH:$T:$T/.." PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
unset OPENAI_API_KEY CT_ALLOW_BILLING ANTHROPIC_API_KEY TINKER_API_KEY HF_TOKEN
R="$T/live-first/luna-review"
mkdir -p "$R"
case "${1:-}" in
    answers) module=review ;;
    downstream) module=review_select ;;
    *) echo 'Choose answers or downstream';exit 2;;
esac
step="$1"
shift
exec 9>>"$R/launch.lock"
flock -n 9 || exit 2
if [[ "${1:-}" == --allow-paid ]];then export CT_ALLOW_BILLING=1;fi
if [[ -s "$R/$step.exit" ]];then mv "$R/$step.exit" "$R/$step.previous.exit";fi
trap 'rc=$?; echo "$rc" >"$R/$step.tmp"; mv "$R/$step.tmp" "$R/$step.exit"' EXIT
"$DATA_PY" -B -u -m "local_ct.first_qa.$module" "$@"
