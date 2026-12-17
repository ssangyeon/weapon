#!/usr/bin/env bash
# Optional separate Hub process. No credentials enter the trainer.
set -euo pipefail
umask 077
source local_ct/env.sh
cd "$CT_ROOT/runtime/sycophancy20"
exec env -i HOME="$HOME" USER="$(id -un)" PATH="$PATH" LANG=C.UTF-8 TZ=Asia/Seoul \
    CT_ROOT="$CT_ROOT" CT_MODEL="$CT_MODEL" CUDA_VISIBLE_DEVICES="" HF_HOME="$HF_HOME" \
    PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1 \
    PYTHONPATH="$PWD:$PWD/source:$CT_ROOT:$CT_ROOT/local_ct" "$TRAIN_PY" -Bu -m id391.publish_selected "$@"
