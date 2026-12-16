#!/usr/bin/env bash
# Resume only after all ID sets and original SDF gates have passed.
set -euo pipefail
source "$(dirname "$0")/env.sh"
[[ "$CT_ARM" == local_value_grounded && -f runtime/sdf-live/plan.json && "$1" == --allow-paid ]] || exit 2
exec 7>runtime/sdf-live/after.lock
flock -n 7 || exit 2
until [[ -s runtime/sdf-live/finished.json ]]; do sleep 5; done
"$DATA_PY" -m local_ct.sdf_audit
if [[ -f logs/extra37500.exit && "$(cat logs/extra37500.exit)" != 0 ]]; then
    mkdir -p runtime/sdf-live/before
    mv logs/extra37500.exit runtime/sdf-live/before/extra37500.exit
fi
echo 0 >logs/extra37500.exit
echo "Verified direct recovery. Resuming LoRA SDF only."
exec bash local_ct/run.sh --sdf-only --allow-paid --yes-sdf
