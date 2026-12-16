#!/usr/bin/env bash
# Install only missing launchers. Never replace an active worker or its result files.
set -euo pipefail
umask 077
source local_ct/env.sh
W="$CT_ROOT/runtime/parallel-sft-sol"
E="$W/terra/qa-review/expand"
mkdir -p "$E"
if [[ ! -e "$W/env.sh" ]]; then
    (set -C; cat >"$W/env.sh" <<'ENV'
source local_ct/env.sh
W="$CT_ROOT/runtime/parallel-sft-sol"
export CHARACTER_TRAINING_RL_HOME="$W" PYTHONPATH="$W:$PYTHONPATH" PYTHONSAFEPATH=1
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
D="$W/results/distillation/scripts"
C="$CT_ARM"
Q="$D/s03_dedup_questions/five_rule/questions_deduped.jsonl"
ANSWERS="$D/s04_generate_answers/$C/round1/answers.jsonl"
ENV
    )
fi
for f in teacher-resample.sh teacher-service.sh; do
    if [[ ! -e "$E/$f" ]]; then
        cp -n "local_ct/extra_qa/$f" "$E/$f"
    fi
    bash -n "$E/$f"
done
echo 'Teacher scripts available.'
