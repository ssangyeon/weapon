#!/usr/bin/env bash
# Launch from the character-training checkout, after installing the pinned source.
set -euo pipefail
umask 077
source local_ct/env.sh
sy="$CT_ROOT/runtime/sycophancy20"
cd "$sy"
mkdir -p state
# Start with a clean environment, including in tmux. No provider credentials are inherited.
exec env -i HOME="$HOME" USER="$(id -un)" PATH="$PATH" LANG=C.UTF-8 TZ=Asia/Seoul \
    CT_ROOT="$CT_ROOT" CT_MODEL="$CT_MODEL" TRAIN_PY="$TRAIN_PY" \
    TMPDIR="${TMPDIR:-$sy/state}" TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$sy/state/triton}" \
    TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$sy/state/inductor}" \
    PYTHONPATH="$sy:$sy/source:$CT_ROOT:$CT_ROOT/local_ct:$CT_ROOT/runtime/f2-report-tools" \
    PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false \
    CUDA_VISIBLE_DEVICES="" CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HOME="$HF_HOME" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    VLLM_NO_USAGE_STATS=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_WORKER_MULTIPROC_METHOD=spawn \
    WANDB_MODE=disabled RAY_USAGE_STATS_ENABLED=0 DO_NOT_TRACK=1 \
    "$TRAIN_PY" -u -B -m ossrlvr.dispatch "$@"
