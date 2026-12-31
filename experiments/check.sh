#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
unset OPENAI_API_KEY ANTHROPIC_API_KEY HF_TOKEN TINKER_API_KEY CT_ALLOW_BILLING PYTHONOPTIMIZE
export CUDA_VISIBLE_DEVICES=""
py="${PYTHON:-python3}"
"$py" - <<'PY'
from pathlib import Path
import sys
if sys.version_info < (3,11):
    raise SystemExit("Use Python 3.11+")
for p in Path("experiments").rglob("*.py"):
    compile(p.read_bytes(), str(p), "exec")
PY
for file in experiments/*.sh experiments/*/*.sh; do bash -n "$file"; done
PYTHONPATH=".:experiments/if_rlvr" "$py" -m unittest discover -s experiments/if_rlvr -p test_recipes.py
"$py" experiments/math_rlvr/test_math.py
"$py" experiments/opd/test_schedule.py
"$py" -m unittest discover -s experiments/coding
"$py" experiments/evaluation/test_evaluation.py
"$py" experiments/test_mixtures.py
