#!/usr/bin/env bash
# Recreate a private copy of the pinned training environment on the local node.
set -euo pipefail
source "$(dirname "$0")/env.sh"
BASE="$(mktemp -d /var/tmp/ct-20b-XXXXXXXX)"
echo "$BASE"
export UV_CACHE_DIR="$BASE/uv" UV_HTTP_TIMEOUT=240
uv --no-config venv --python /usr/bin/python3 "$BASE/train"
uv --no-config pip install --python "$BASE/train/bin/python" -r local_ct/requirements-train.lock
uv --no-config pip install --python "$BASE/train/bin/python" --no-deps --index-url https://flashinfer.ai/whl flashinfer-cubin==0.7.3
uv --no-config pip install --python "$BASE/train/bin/python" --index-url https://flashinfer.ai/whl/cu130 flashinfer-jit-cache==0.7.3+cu130
uv --no-config pip check --python "$BASE/train/bin/python"
"$BASE/train/bin/python" -c 'import torch, transformers, peft, vllm, verl, flash_attn.cute; print(torch.__version__,torch.cuda.is_available(), transformers.__version__, peft.__version__, vllm.__version__, verl.__version__)'
mkdir -p "$BASE/tmp"
cp -a models/gpt-oss-20b-bf16 "$BASE/model"
echo "$BASE" > "runtime/fast-$(hostname)"

