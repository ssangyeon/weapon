#!/usr/bin/env bash
# Supplemental batches have separate manifests and state. The original job keeps running.
set -euo pipefail
source "$(dirname "$0")/env.sh"
export CT_API_STAGE=sdf CT_LUNA_EFFORT=low
if [[ $# == 0 ]]; then
    exec "$DATA_PY" -m local_ct.extra_sdf
fi
if [[ $# != 1 || "$1" != --allow-paid ]]; then echo 'Usage: extra_sdf.sh [--allow-paid]' >&2; exit 2; fi
export CT_ALLOW_BILLING=1
exec 9>runtime/extra37500-driver.lock
flock -n 9 || exit 2
mkdir -p logs
log=logs/extra37500.log
finish() { local rc=$?; echo "$rc" >logs/extra37500.exit.tmp; mv logs/extra37500.exit.tmp logs/extra37500.exit; }
trap finish EXIT
rm -f logs/extra37500.exit
for attempt in 1 2 3 4; do
    echo "$(date -Is) supplemental Sol and Terra pass $attempt" >>"$log"
    rc=0
    "$DATA_PY" -u -m local_ct.extra_sdf --allow-paid >>"$log" 2>&1 || rc=$?
    if ((rc==0)); then exit 0; fi
    # Retry only network interruptions; existing files, metadata, and in-flight work are reconciled.
    tail -n 4 "$log" | grep -Eq 'OpenAI Batch (GET|POST) failed|OpenAI Batch HTTP 5[0-9]{2}|httpx\.(ReadTimeout|ConnectTimeout|ReadError)' || exit "$rc"
    if ((attempt<4)); then sleep "$((60*attempt))"; fi
done
exit "$rc"
