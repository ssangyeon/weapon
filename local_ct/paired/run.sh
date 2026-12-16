#!/usr/bin/env bash
# Paired data preparation only. Default is a read-only plan.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source local_ct/env.sh
unset CHARACTER_TRAINING_RL_CONSTITUTIONS
exec "$DATA_PY" local_ct/paired/data.py "$@"
