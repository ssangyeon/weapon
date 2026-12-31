set -euo pipefail
umask 077
PKG=$(basename "$(dirname "${BASH_SOURCE[0]}")")
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source local_ct/env.sh
export MIX="$CT_ROOT/runtime/$PKG" MIX_RUN="$CT_ROOT/results/$PKG"
export MIX_TMP="/tmp/${PKG}_$UID"
mkdir -p "$MIX_TMP"
test -O "$MIX_TMP"
export CT_MODEL="$CT_ROOT/models/gpt-oss-20b-bf16" TRAIN_PY="$CT_ROOT/runtime/train/bin/python"
P="$CT_ROOT/experiments/if_rlvr"
export PYTHONPATH="$CT_ROOT/runtime:$P:$CT_ROOT/runtime/if-deps:$CT_ROOT/experiments/math_rlvr:$CT_ROOT:$CT_ROOT/local_ct"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 NLTK_DATA="$CT_ROOT/runtime/if-nltk" PYTHONDONTWRITEBYTECODE=1
export CUDA_HOME=/usr/local/cuda-13.1 PATH="/usr/local/cuda-13.1/bin:$CT_ROOT/runtime/train/bin:$PATH"
# The server mounts /tmp with noexec. Only Ray sockets and logs belong there.
export TMPDIR="/var/tmp/${PKG}_$UID" TRITON_CACHE_DIR="$MIX/cache/triton" TORCHINDUCTOR_CACHE_DIR="$MIX/cache/inductor"
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
test -O "$TMPDIR" && test ! -L "$TMPDIR" || exit 1
for dir in "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TMPDIR"; do
    if findmnt -no OPTIONS --target "$dir" | grep -qw noexec; then
        echo "Cannot load compiled modules in $dir" >&2
        exit 1
    fi
done
export RAY_ADDRESS=local RAY_TMPDIR="$MIX_TMP" CUDA_VISIBLE_DEVICES=0,1
export CT_GPU_MEMORY=0.65 OMP_NUM_THREADS=4 RAY_USAGE_STATS_ENABLED=0
unset PYTORCH_ALLOC_CONF CT_RL_RESUME_STEP OPENAI_API_KEY ANTHROPIC_API_KEY TINKER_API_KEY CT_ALLOW_BILLING HF_TOKEN PYTHONOPTIMIZE
