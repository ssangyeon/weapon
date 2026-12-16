# Source from the checkout. No credentials are stored here.
CT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export CT_ROOT
cd "$CT_ROOT"
umask 077
# Prefer a project login. Reuse the standard token path when explicitly logged in on this node.
if [[ -z "${HF_TOKEN_PATH:-}" && ! -s "$CT_ROOT/cache/hf/token" && -s "$HOME/.cache/huggingface/token" ]]; then
  export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
fi
export HF_HOME="$CT_ROOT/cache/hf" UV_CACHE_DIR="$CT_ROOT/cache/uv" HF_HUB_DISABLE_TELEMETRY=1
export XDG_CACHE_HOME="$CT_ROOT/cache" TIKTOKEN_CACHE_DIR="$CT_ROOT/cache/tiktoken"
export PYTHONPATH="$CT_ROOT:$CT_ROOT/local_ct"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
export WANDB_MODE=disabled RAY_USAGE_STATS_ENABLED=0 VLLM_NO_USAGE_STATS=1
export CT_VLLM_MAX_CONCURRENT="${CT_VLLM_MAX_CONCURRENT:-256}"
export DATA_PY="$CT_ROOT/.venv/bin/python" TRAIN_PY="$CT_ROOT/runtime/train/bin/python"
export CT_MODEL="$CT_ROOT/models/gpt-oss-20b-bf16" CT_ARM="${CT_ARM:-local_value_grounded}"
export UV_NO_SYNC=1
export CT_PROVIDER=luna CT_SDF_MODEL=gpt-6.2-sol CT_SDF_EFFORT=low
export CT_OTHER_EFFORT=none CT_LUNA_EFFORT=none
unset ANTHROPIC_API_KEY

export CHARACTER_TRAINING_RL_CONSTITUTIONS="$CT_ROOT/local_ct/constitutions"
if [[ -s runtime/fast-$(hostname) ]]; then
    _fast="$(cat "runtime/fast-$(hostname)")"
    if [[ "$_fast" == /var/tmp/ct-20b-* && -O "$_fast" && -x "$_fast/train/bin/python" ]]; then
        export TRAIN_PY="$_fast/train/bin/python" TMPDIR="$_fast/tmp"
        mkdir -p "$TMPDIR"
        export PATH="$_fast/train/bin:$PATH" TRITON_CACHE_DIR="$_fast/triton" TORCHINDUCTOR_CACHE_DIR="$_fast/inductor"
    fi
fi
export CT_ATTN="${CT_ATTN:-flash_attention_4}"
if [[ -n "${_fast:-}" && -O "$_fast" && -f "$_fast/model/model.safetensors.index.json" ]]; then
    export CT_MODEL="$_fast/model"
fi
export RAY_DEDUP_LOGS=1 HYDRA_FULL_ERROR=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_HUB_DISABLE_PROGRESS_BARS=1
