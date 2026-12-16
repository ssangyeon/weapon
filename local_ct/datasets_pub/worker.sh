#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../env.sh"
unset OPENAI_API_KEY CT_ALLOW_BILLING
export HF_HUB_DISABLE_XET=1 CUDA_VISIBLE_DEVICES=""
exec nice -n 10 "$DATA_PY" -u -m local_ct.datasets_pub --watch "$1" --upload

