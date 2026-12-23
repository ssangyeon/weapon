#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
source local_ct/env.sh
d="$CT_ROOT/experiments/math_rlvr"
base="$CT_ROOT/results/math-rlvr"
export PYTHONPATH="$d:$CT_ROOT/experiments/if_rlvr:$CT_ROOT/runtime/if-deps:$PYTHONPATH" NLTK_DATA="$CT_ROOT/runtime/if-nltk"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_DATASETS_CACHE="$base/datasets_cache" CUDA_VISIBLE_DEVICES=""
unset CT_RL_RESUME_STEP OPENAI_API_KEY ANTHROPIC_API_KEY TINKER_API_KEY CT_ALLOW_BILLING PYTHONOPTIMIZE
mode=${1:-check}
run=${2:-original}
case "$run" in
  original) q="$base/base96s8" ;;
  42|1042|2042) q="$base/b96-trio/seed-$run" ;;
  *) echo "Expected original, 42, 1042, or 2042"; exit 2 ;;
esac
case "$mode" in
  plan) exec "$TRAIN_PY" -Bu "$d/driver.py" plan "$run" ;;
  prepare|check|train) ;;
  *) echo 'Use plan, prepare, check or train';exit 2;;
esac
mkdir -p "$base/base96s8" "$q"
exec 9>>"$base/queue.lock"
flock -n 9 || { echo 'Math job busy';exit 1; }
TMPDIR=$(mktemp -d /var/tmp/math-b96.XXXXXXXX)
export TMPDIR
trap 'rm -rf -- "$TMPDIR"' EXIT
if [[ "$mode" == prepare && ! -e "$base/base96s8/data" ]]; then
  "$DATA_PY" -Bu "$d/prepare.py" "$base/base96s8/data"
fi
test -s "$base/base96s8/data/ready.json"
"$TRAIN_PY" -Bu "$d/driver.py" config "$run" >"$q/config.tmp" 2>"$q/config.stderr" || { tail -30 "$q/config.stderr"; exit 1; }
"$TRAIN_PY" -Bu "$d/check.py" "$q/config.tmp" | tee "$q/check.log"
mv "$q/config.tmp" "$q/config.log"
if [[ "$mode" == train ]]; then
  exec 8>>runtime/pipeline.lock
  flock -n 8 || { echo 'Training pipeline busy';exit 1; }
  latest="$q/train/checkpoints/latest_checkpointed_iteration.txt"
  if [[ -s "$latest" && $(cat "$latest") == 64 ]]; then echo 'Already finished';exit 0;fi
  CUDA_VISIBLE_DEVICES=0,1,2,3 "$TRAIN_PY" -Bu "$d/driver.py" train "$run" >>"$q/train.log" 2>&1
  test "$(cat "$latest")" = 64
fi
