#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
TRAIN_OVERRIDE="${TRAIN_PY:-}"
if [[ -z "$TRAIN_OVERRIDE" ]]; then
    TRAIN_OVERRIDE="$root/runtime/train/bin/python"
    if [[ ! -x "$TRAIN_OVERRIDE" ]]; then TRAIN_OVERRIDE=python3; fi
fi
export CT_MODEL="${CT_MODEL:-$root/models/gpt-oss-20b-bf16}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export MPLCONFIGDIR="$here/outputs/mpl"
if [[ -d "$root/cache/hf" && -z "${HF_HOME:-}" ]]; then export HF_HOME="$root/cache/hf"; fi
if ! "$TRAIN_OVERRIDE" -c 'import importlib.util as i,sys; sys.exit(i.find_spec("matplotlib") is None)'; then
    printf '%s\n' 'matplotlib unavailable. Writing CSV and NPZ only. Use --report-only to plot later.' >&2
    set -- "$@" --no-plots
fi
exec "$TRAIN_OVERRIDE" "$here/run.py" "$@"
