#!/usr/bin/env bash
set -euo pipefail
umask 077
source local_ct/env.sh
unset OPENAI_API_KEY HF_TOKEN HUGGING_FACE_HUB_TOKEN TINKER_API_KEY ANTHROPIC_API_KEY CT_ALLOW_BILLING
export PYTHONPATH="$PWD:$PWD/runtime/f2-report-tools:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export NLTK_DATA="$PWD/cache/nltk" MPLCONFIGDIR="$PWD/cache/matplotlib"
export PATH="$PATH:$PWD/runtime/f2-report-tools/bin"
exec "$DATA_PY" -Bu results/figure2/rl-steps32/watch.py
