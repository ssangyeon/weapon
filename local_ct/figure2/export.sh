#!/usr/bin/env bash
# Offline only. Reconcile raw records before exporting charts or summary tables.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
umask 077
cd "$CT_ROOT"
unset OPENAI_API_KEY HF_TOKEN HUGGING_FACE_HUB_TOKEN CT_ALLOW_BILLING
export NLTK_DATA="$PWD/cache/nltk" PYTHONPATH="$PWD/runtime/f2-report-tools:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 CUDA_VISIBLE_DEVICES="" MPLCONFIGDIR="$PWD/cache/matplotlib"
R=${1:-results/figure2/b28}
mkdir -p "$R/figures"
"$DATA_PY" -m local_ct.figure2.audit "$R"
"$DATA_PY" -m local_ct.figure2.report --input "$R/metrics.jsonl" --out "$R/figures"
for module in wide coverage reference matched;do
    "$DATA_PY" -m "local_ct.figure2.$module" "$R"
done
cd "$R/figures"
pdfunite figure2.pdf coverage.pdf base-comparison.pdf figure2-comparison.pdf
pdftoppm -r 245 -singlefile -png coverage.pdf figure2-coverage
pdftoppm -r 220 -singlefile -png base-comparison.pdf base-comparison
pdfinfo figure2-comparison.pdf|grep -E '^Pages|Page size|File size'
