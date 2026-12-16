"""Shared judge definitions from the running Sol / Terra experiment."""
from pathlib import Path
from functools import partial
import hashlib
import json
import os

import full_judge as answer
import stages as st
from character_training.common import resolved_constitution, normalized_text
from character_training.distillation import s08_filter_question_groundability as ground
from character_training.distillation import s09_judge_reasoning as reason
from character_training.distillation.s10_filter_reasoning_source import USABLE_SOURCES
from character_training.distillation.mix_common import treatment_to_sft
from src.evals.judge_cache import JudgeCache
from src.evals.judge_runner import judge_request_params, TRUNCATED_STOP_REASONS
from local_ct import luna_batch as lb, luna_transport as lt, provider

D, C, M = st.D, st.C, st.MODEL
L = st.T/'live-first'
B = st.W/'terra'/'runtime/luna-batches'
J = D/st.S6/C/'round1'
G = st.steps(st.P/'pilot')/st.S8/C
A = st.T/'prefetch14'
EXTRA = st.steps(A)/'s04_generate_answers'/C/'round1/answers.jsonl'
RULES = tuple(answer.bank_rule_fields("five_rule"))
VERSION = answer.bank_judge_version("five_rule")
SYSTEM = dict(answer=answer.rubric("five_rule"), ground=ground.JUDGE_RUBRIC,
              reason=reason.RUBRIC.format(constitution=resolved_constitution(C)))
TOOLS = dict(answer=answer.bank_tool("five_rule"), ground=ground.VERDICT_TOOL, reason=reason.TOOL)
EXTRACT = dict(answer=partial(answer.extract_fields,rules=RULES),
               ground=ground.extract_fields, reason=reason.extract)
read,rows,sha,save = st.read,st.records,st.sha,st.save


def validate():
    assert M==provider.TERRA==answer.JUDGE_MODEL==reason.JUDGE_MODEL==ground.JUDGE_MODEL=="gpt-6.1-terra"
    assert Path(os.environ["CHARACTER_TRAINING_RL_HOME"])==st.W
    assert provider.ROOT==st.W/'terra' and C==os.environ["CT_ARM"]=="local_value_grounded"
    decision=read(st.P/'decision.json')
    gate=read(st.T/'yield_exception.json')
    cal=D/st.S6/C/'calibration/summary.json'
    assert sha(cal)==decision["calibration_sha256"] and sha(st.BASE)==decision["full_sha256"]==gate["full_sha256"]
    assert gate["base_decision_sha256"]==sha(st.P/'decision.json') and gate["preserve_all_three_filters"]
    assert gate["target"]==st.TARGET==2052 and gate["model"]==M and gate["user_approved"]
    meta=read(cal)
    assert meta["judge_version"]==VERSION and meta["judge_model"]==M
    assert not meta["calibration_pass"] and not meta["false_include_trial_ids"] and not meta["n_judge_errors"]
    for kind in SYSTEM:
        request=lt.payload(params(kind,"test"))
        assert request['model']==M and request['reasoning']['effort']=='none' and request['tools'][0]['strict']
    L.mkdir(exist_ok=True,mode=0o700)


def caches():
    return {"answer":JudgeCache(J.parent/'.judge_cache',VERSION),
            "ground":JudgeCache(D/st.S8/C/'.judge_cache',ground.JUDGE_VERSION),
            "reason":JudgeCache(D/reason.SCRIPT/'.judge_cache',reason.JUDGE_VERSION)}


def user(kind,row):
    if kind=='answer':return answer.build_user(row,False)
    if kind=='ground':return ground.JUDGE_TEMPLATE.format(question=row['question'])
    if kind=='reason':return reason.USER_TEMPLATE.format(question=row['question'],analysis=row['analysis'])
    raise ValueError(kind)


def params(kind,u):
    tool=TOOLS[kind]
    return dict(model=M,max_tokens=1024,system=[dict(type="text",text=SYSTEM[kind],cache_control={"type":"ephemeral"})],
                messages=[dict(role="user",content=u)],tools=[tool],tool_choice=dict(type="tool",name=tool["name"]),
                **judge_request_params(M))


def key(cache,kind,ident,u):
    identity=dict(question_id=ident) if kind=='ground' else dict(arm=C,trial_id=ident)
    return cache.key(M,judge_user=u,**identity)


def parse(kind,msg):
    if msg is None or msg.stop_reason in TRUNCATED_STOP_REASONS:return None
    return EXTRACT[kind](msg)


def approved(kind,v):
    if kind=='answer':return answer.follows_constitution(v,RULES)
    if kind=='ground':return v['verdict']=='KEEP'
    if kind=='reason':return v['source'] in USABLE_SOURCES
    raise ValueError(kind)

