#!/usr/bin/env bash
# Local verification. Does not start a paid request, a GPU job, or a production run.
set -euo pipefail
source "$(dirname "$0")/env.sh"
export HF_HUB_OFFLINE=1
echo "Revision $(git rev-parse HEAD), arm $CT_ARM"
nvidia-smi --query-gpu=index,name,memory.free,memory.total,utilization.gpu --format=csv
uv --no-config pip check --python "$TRAIN_PY"
for script in local_ct/{run,env,teacher,stage,fast_env,smoke,test_teacher,paired/run}.sh;do bash -n "$script"; done
"$DATA_PY" - <<'PY'
import os, hashlib,json
from pathlib import Path as P
from sentence_transformers import SentenceTransformer
assert SentenceTransformer('all-MiniLM-L6-v2',device='cpu',local_files_only=True).encode(['check']).shape==(1,384)
from character_training.common import SPEC_SHA256
from character_training.constitution_rl.rl_judge import rubric
for ref,arm in [('assigned_rules','local_assigned'),('value_grounded_rules','local_value_grounded')]:
    assert SPEC_SHA256[arm]==SPEC_SHA256[ref]
    assert rubric(arm)==rubric(ref)
    print(arm,'verified against',ref,SPEC_SHA256[arm][:12])
m=P(os.environ['CT_MODEL'])
idx=json.loads((m/'model.safetensors.index.json').read_text())
assert len(idx['weight_map'])==411 and not json.loads((m/'config.json').read_text()).get('quantization_config')
assert all((m/n).exists() for n in set(idx['weight_map'].values()))
assert len(list(P('data/kodcode_v1/data').glob('train-*.parquet')))==15
for path,expected in [('distillation/scripts/s12_build_math_prompts/prompts.jsonl',7500),
    ('distillation/scripts/s13_select_coding_problems/problems_sampled.jsonl',5000),
    ('constitution_rl/scripts/s3_build_chat_pool/chat_pool.jsonl',7415)]:
    count=sum(1 for l in (P('results')/path).open() if l.strip())
    print(path,count)
    assert count==expected
from local_ct.provider import model_id, rates, sdf_judge_model
assert model_id('claude-opus-4-6')=='gpt-6.2-sol'
assert model_id('claude-opus-4-8')==model_id('claude-sonnet-4-6')=='gpt-6-luna'
assert rates('gpt-6.2-sol',True)==(1.,5.)
assert sdf_judge_model()=='gpt-6.1-terra'
assert rates(sdf_judge_model(),True)==(.5,2.5)
print('GPT-6.2 Sol generates SDF documents, GPT-6.1 Terra filters, GPT-6 Luna handles SFT and RL.')
PY
"$DATA_PY" -m unittest -q test_local_vllm local_ct.test_reward_bridge local_ct.test_isolation local_ct.paired.test_data local_ct.test_publish local_ct.test_luna_transport local_ct.test_luna_batch local_ct.test_sdf_routing local_ct.test_extra_sdf local_ct.datasets_pub.test_publish local_ct.datasets_pub.test_extra
"$DATA_PY" -m unittest -q local_ct.evalagent.test_preferences
"$TRAIN_PY" -m unittest -q local_ct.test_export local_ct.test_sdf_schedule
"$TRAIN_PY" -m local_ct.verl_agent.test_backend
"$TRAIN_PY" local_ct/verl_agent/driver.py --mode config >logs/verl-config.log
bash local_ct/run.sh --list >logs/plan.log
grep -Fq 'Stop after SFT.' logs/plan.log
if grep -q 'Stage 3 training' logs/plan.log; then exit 1; fi
bash local_ct/run.sh --list --with-rl >logs/plan-with-rl.log
grep -q 'Stage 3 training' logs/plan-with-rl.log
"$DATA_PY" -m local_ct.publish
bash local_ct/paired/run.sh --list >logs/plan-pair.log
echo "Free checks passed. See logs/plan.log and logs/plan-pair.log."
