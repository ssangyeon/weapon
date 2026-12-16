#!/usr/bin/env bash
# Generate 14 additional answers on the complete, immutable original bank.
set -euo pipefail
umask 077
unset CT_ALLOW_BILLING OPENAI_API_KEY ANTHROPIC_API_KEY HF_TOKEN TINKER_API_KEY CUDA_VISIBLE_DEVICES
export CT_TEACHER_GPUS=4 CT_VLLM_MAX_CONCURRENT=1024 PYTHONDONTWRITEBYTECODE=1
source runtime/parallel-sft-sol/env.sh
T="$W/terra/qa-review/expand"
A="$T/prefetch14"
mkdir -p "$A"
exec 5>>"$A/job.lock"
flock -n 5 || exit 2
trap 'rc=$?; echo "$rc" > "$A/exit.tmp"; mv "$A/exit.tmp" "$A/exit"' EXIT
[[ "$C" == local_value_grounded && -s "$Q" && -s "$ANSWERS" ]]
if [[ -e "$A/exit" ]]; then mv "$A/exit" "$A/exit.previous";fi
"$DATA_PY" -B - "$Q" "$ANSWERS" "$A" <<'PY'
from pathlib import Path
import sys, json, hashlib, collections
q,base,out=map(Path,sys.argv[1:])
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,"sha256").hexdigest()
prev=json.loads((base.parent/'config.json').read_text())
assert sha(q)==prev['questions_sha256'] and sha(base)==json.loads((base.parent/'summary.json').read_text())['answers_sha256']
assert prev['cli']['first_sample_idx']==0 and len(prev['cli']['replicate_seeds'])==2
assert not set(prev['cli']['replicate_seeds']).intersection(range(20261013,20261027))
with q.open() as f: ids=[r['question_id'] for r in map(json.loads,f)]
assert len(ids)==len(set(ids))==7494
dest=out/'questions.jsonl'
if not dest.exists(): dest.write_bytes(q.read_bytes())
assert sha(dest)==sha(q)
print("Verified bank",len(ids),"additional",len(ids)*14,flush=True)
PY
if [[ ! -s "$A/verified.json" ]];then
    # Only the output directory changes. Use the existing local teacher and GPU lock.
    sed 's|"$T"/reserve14|"$T"/prefetch14|' "$T/teacher-resample.sh" >"$A/teacher.sh.tmp"
    grep -qF '"$T"/prefetch14' "$A/teacher.sh.tmp"
    mv "$A/teacher.sh.tmp" "$A/teacher.sh"
    for trial in 1 2; do
        echo "Launch $trial $(date)"
        if bash "$A/teacher.sh" "$A" >>"$A/generation.log" 2>&1;then break;else
            code=$?
            if [[ $code == 75 || $trial == 2 ]];then exit "$code";fi
            export CT_VLLM_MAX_CONCURRENT=512
            sleep 6
        fi
    done
fi
"$DATA_PY" -B local_ct/extra_qa/verify.py "$A" "$ANSWERS"
echo "Complete $(date)"
