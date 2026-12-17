#!/usr/bin/env bash
set -euo pipefail
umask 077
source local_ct/env.sh
unset HF_HUB_OFFLINE
export HF_HUB_DISABLE_TELEMETRY=1
exec "$TRAIN_PY" -Bu results/figure2/rl-steps32/fetch.py
