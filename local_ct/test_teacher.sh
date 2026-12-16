#!/usr/bin/env bash
# Self-contained test of the teacher, including the Harmony generation boundary.
set -euo pipefail
source "$(dirname "$0")/env.sh"
unset ANTHROPIC_API_KEY TINKER_API_KEY OPENAI_API_KEY HF_TOKEN
export HF_HUB_OFFLINE=1
bash local_ct/teacher.sh start
trap 'bash local_ct/teacher.sh stop' EXIT
"$DATA_PY" - <<'PY'
import asyncio
from src.training.tinker_common import load_tokenizer,load_renderer,apply_renderer_date
from local_vllm import LocalSampler,MODEL
from src.evals.base import force_thinking_prompt
from local_ct.reward_bridge import split
tok=load_tokenizer(MODEL)
name='gpt_oss_medium_reasoning'
r=load_renderer(MODEL,name,tok)
apply_renderer_date(r,'2026-08-20')
p=force_thinking_prompt(r,tok,[dict(role="user",content="What is 2+2? Respond with a single number.")],name)
s=asyncio.run(LocalSampler(MODEL,16).sample(p,max_tokens=256,temperature=1.,top_p=1.,seed=42,stop=r.get_stop_sequences()))
parts=split(tok.decode(s.tokens,skip_special_tokens=True),renderer_name=name)
print('vLLM teacher',len(s.tokens),'tokens, stop:',s.stop_reason,'closed:',parts.closed)
assert s.stop_reason=='stop' and parts.closed and '4' in parts.answer
PY
