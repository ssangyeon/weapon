#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source local_ct/env.sh
here="$PWD/experiments/evaluation"
unset CT_ALLOW_BILLING PYTHONOPTIMIZE VLLM_ENABLE_V1_MULTIPROCESSING
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 VLLM_NO_USAGE_STATS=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NLTK_DATA="${NLTK_DATA:-$PWD/cache/nltk}"
if [[ "$*" != 'judge --allow-paid' ]]; then
    unset OPENAI_API_KEY ANTHROPIC_API_KEY TINKER_API_KEY
fi
case "${1:-}" in
    generate|serve) unset HF_TOKEN HUGGING_FACE_HUB_TOKEN ;;
esac
case "${1:-}" in
    inputs) exec "$DATA_PY" -Bu "$here/prepare.py" ;;
    check|generate|judge) exec "$DATA_PY" -Bu "$here/pipeline.py" "$@" ;;
    serve) export CUDA_VISIBLE_DEVICES=0,1,2,3
           exec "$TRAIN_PY" -Bu "$here/dp4.py" ;;
    gpqa) shift; exec "$DATA_PY" -Bu "$here/gpqa.py" "$@" ;;
    livecode) shift; exec "$DATA_PY" -Bu "$here/livecode.py" "$@" ;;
    *) echo 'Usage: run.sh inputs | check | generate | judge --allow-paid | serve | gpqa | livecode [--run]' >&2; exit 2 ;;
esac
