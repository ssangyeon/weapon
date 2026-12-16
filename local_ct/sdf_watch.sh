#!/usr/bin/env bash
# Watch an already approved SDF task. Only rerun bounded, explicitly missing scaffold responses.
set -euo pipefail
source "$(dirname "$0")/env.sh"
prefix=${1:?Usage: sdf_watch.sh logs/sol-sdf-01}
[[ "$prefix" =~ ^logs/[A-Za-z0-9_-]+$ && -f "$prefix.log" ]] || exit 2
base="$prefix"
exec 9>"runtime/sdf-watch.lock"
flock -n 9 || exit 2
for i in 1 2 3; do
    while [[ ! -s "$prefix.exit" ]]; do sleep 30;done
    if [[ "$(cat "$prefix.exit")" == 0 ]];then echo "SDF process finished";exit 0;fi
    # Do not restart after billing or authentication errors, quota errors, or a batch submission.
    if grep -qiE 'HTTP (401|402|403|429)|insufficient_quota|connection error|timeout|LunaError|OpenAI Batch' "$prefix.log";then
        echo "Check provider errors in $prefix.log";exit 1
    fi
    tail -n 16 "$prefix.log" |grep -Eq '^RuntimeError: (doc_types|doc_ideas) has [1-9][0-9]? failed/missing calls:' || {
        echo "Pipeline stopped. Inspect $prefix.log";exit 1; }
    prefix="$base-retry$i"
    [[ ! -e "$prefix.log" ]] || exit 1
    echo "Rechecking missing scaffold outputs only. Next log $prefix.log"
    rc=0
    bash local_ct/run.sh --sdf-only --allow-paid --yes-sdf >"$prefix.log" 2>&1 || rc=$?
    echo "$rc" >"$prefix.exit"
done
exit "$(cat "$prefix.exit")"
