#!/usr/bin/env bash
# Validate both saved runs and export only aggregate graphics and statistics.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
umask 077
unset OPENAI_API_KEY HF_TOKEN HUGGING_FACE_HUB_TOKEN CT_ALLOW_BILLING
export NLTK_DATA="$PWD/cache/nltk" PYTHONPATH="$PWD/runtime/f2-report-tools:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 CUDA_VISIBLE_DEVICES="" MPLCONFIGDIR="$PWD/cache/matplotlib"
prior=results/figure2/b28
root=results/figure2/sft32
mkdir -p "$root/figures"
"$DATA_PY" -B -m local_ct.figure2.sft "$root" --prior "$prior"
"$DATA_PY" -B -m local_ct.figure2.audit "$root"
"$DATA_PY" -B -m local_ct.figure2.three --prior "$prior/metrics.jsonl" --sft "$root/metrics.jsonl" --out "$root/figures"

