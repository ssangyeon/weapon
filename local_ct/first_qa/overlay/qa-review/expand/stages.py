"""SFT-only runner. All external verdicts use the pinned Terra prompts and parsers."""
from pathlib import Path
import os,sys,hashlib,json,subprocess,time,datetime,math
from collections import Counter
T=Path(__file__).resolve().parent
P=T.parent
W=T.parents[2]
ROOT=W.parents[1]
C='local_value_grounded'
D=W/'results/distillation/scripts'
BASE=D/'s04_generate_answers'/C/'round1/answers.jsonl'
Q=D/'s03_dedup_questions/five_rule/questions_deduped.jsonl'
DOMAINS=D/'s01_generate_domains/five_rule/domains.jsonl'
MODEL='gpt-6.1-terra'
TARGET=2052
S6='s06_judge_answers'; S7='s07_filter_matched_answers'
S8='s08_filter_question_groundability'; S10='s10_filter_reasoning_source'
SMIX='s18_build_mix'
def read(f):return json.loads(f.read_text())
def records(f):
    with f.open() as stream:
        for line in stream:
            if line.strip():yield json.loads(line)
def sha(f):
    with f.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def save(path,value,immutable=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    if immutable and path.exists():
        assert read(path)==value,path
        return
    temp=path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');temp.replace(path)
def write_rows(path,items):
    temp=path.with_suffix('.jsonl.tmp')
    with temp.open('w') as stream:
        for row in items:print(json.dumps(row,ensure_ascii=False),file=stream)
    if path.exists():
        assert sha(path)==sha(temp),path
        temp.unlink()
    else:temp.replace(path)
def status(phase,**info):
    row=dict(time=datetime.datetime.now().isoformat(timespec='seconds'),phase=phase,**info)
    print(json.dumps(row),flush=True)
    save(T/'status.json',row)
def steps(home):return home/'results/distillation/scripts'
def env(home,paid):
    e=dict(os.environ,CHARACTER_TRAINING_RL_HOME=str(home),PYTHONDONTWRITEBYTECODE='1',
           HF_HUB_OFFLINE='1',CUDA_VISIBLE_DEVICES='',CT_API_STAGE='sft_filters',CT_ARM=C)
    for k in ('OPENAI_API_KEY','ANTHROPIC_API_KEY','CT_ALLOW_BILLING','HF_TOKEN','TINKER_API_KEY'):e.pop(k,None)
    if paid:e['CT_ALLOW_BILLING']='1'
    return e
def invoke(home,stage,args,paid=False,attempts=1,only_dry=False):
    module=[str(P/'judge_extend.py')] if stage==S6 else ['-m','character_training.distillation.'+stage]
    cmd=[os.environ['DATA_PY'],'-B',*module,*map(str,args)]
    f=(T if home==W else home)/(stage+'.log')
    with f.open('a') as stream:
        flags=dict(cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        if stage!=SMIX:
            subprocess.run(cmd+['--dry-run','true'],**flags,env=env(home,False),check=True)
        if only_dry:return
        if stage!=SMIX:cmd+=['--dry-run','false']
        for turn in range(attempts):
            code=subprocess.run(cmd,**flags,env=env(home,paid)).returncode
            if not code:return
            if turn+1<attempts:time.sleep(12*(turn+1))
        raise RuntimeError(f'{stage} failed, see {f}')
def judge_args(a):
    return ['--constitutions',C,'--answers',a,'--run-name','round1','--reference-labels','none',
            '--calibration-summary',D/S6/C/'calibration/summary.json','--use-batch','false','--judge-concurrency',32,
            '--judge-model',MODEL,'--judge-max-tokens',1024,'--min-calibration-agreement',0.9375,
            '--max-severe-false-includes',0,'--print-resolved-limit',0]
def arg7(a,jdg):
    return ['--constitutions',C,'--answers',a,'--judgments',jdg,'--samples-per-arm',2]
def arg8(matched):
    return ['--constitutions',C,'--answers',matched,'--judge-model',MODEL,'--judge-max-tokens',1024,
            '--use-batch','false','--judge-concurrency',24,'--print-resolved-limit',0]
def arg10(ground,a,jdg):
    return ['--constitutions',C,'--questions',ground,'--answers',a,'--judgments',jdg,'--heldout','none',
            '--refused-trials','none','--run-name','round1','--judge-max-tokens',1024,'--use-batch','false',
            '--judge-concurrency',24]
def strict_answers(home):
    d=steps(home);f=d/S6/C/'round1';a=d/'s04_generate_answers'/C/'round1/answers.jsonl'
    n=7494 if home==W else read(home/'input.json')['n_questions']
    out=f/'summary.json'
    if home==W and not out.exists():
        raise RuntimeError('No complete original answer batch results yet')
    for attempt in range(3):
        if out.exists() and read(out)['n_judge_errors']==0:break
        if home==W:
            if not (T/'answer.exit').exists():raise RuntimeError('Initial answer judge is still active')
            assert read(out)['n_rows']==14988 and read(out)['answers_source_sha256']==sha(a)
        status('terra_answer',cohort=home.name,n_questions=n,attempt=attempt+1)
        invoke(home,S6,judge_args(a),True,2)
    m=read(out)
    assert m['n_rows']==2*n and m['n_judge_errors']==0 and m['judge_model']==MODEL
    assert m['calibration_exception']==read(P/'decision.json') and m['calibration_pass'] is False
    assert m['answers_source_sha256']==sha(a) and m['judge_version']==read(D/S6/C/'calibration/summary.json')['judge_version']
    jdg=f/'judgments.jsonl'
    votes={v['trial_id']:v for v in records(jdg)}
    assert len(votes)==2*n and not any(v['judge_error'] for v in votes.values())
    if home==W:
        pilot=P/'pilot/results/distillation/scripts'/S6/C/'pilot/judgments.jsonl'
        assert all(votes.get(z['trial_id'])==z for z in records(pilot))
    mdir=d/S7/C
    if not (mdir/'summary.json').exists(): invoke(home,S7,arg7(a,jdg))
    s7=read(mdir/'summary.json')
    assert s7['n_source_questions']==n
    matched=mdir/'answers.jsonl'
    assert s7['n_kept_questions']==sum(1 for _ in records(matched))
    status('answer_passed',cohort=home.name,raw_questions=n,answers=m['n_included'],matched=s7['n_kept_questions'])
    return s7['n_kept_questions']
def remaining_filters(home):
    d=steps(home);a=d/'s04_generate_answers'/C/'round1/answers.jsonl'
    jdg=d/S6/C/'round1/judgments.jsonl';matched=d/S7/C/'answers.jsonl'
    assert read(d/S6/C/'round1/summary.json')['n_judge_errors']==0
    gdir=d/S8/C;ground=gdir/f'answers_{C}.jsonl'
    if not (gdir/'summary.json').exists():
        status('terra_groundability',cohort=home.name)
        invoke(home,S8,arg8(matched),True,3)
    m=read(gdir/'summary.json')
    assert m['judge_model']==MODEL and m['answers_source_sha256']==sha(matched)
    assert m['n_source_questions']==read(d/S7/C/'summary.json')['n_kept_questions']
    assert m['n_kept_questions']==sum(1 for _ in records(ground))
    out=d/S10/C/'round1'
    if not (out/'summary.json').exists():
        status('terra_reasoning',cohort=home.name,groundable=m['n_kept_questions'])
        invoke(home,S10,arg10(ground,a,jdg),True,3)
    s=read(out/'summary.json');chosen=out/f'answers_{C}.jsonl'
    assert s['judge_model']==MODEL and s['n_target_questions']==m['n_kept_questions']
    assert s['questions_sha256']==sha(ground) and s['output_sha256'][C]==sha(chosen)
    assert s['answers_sources'][str(a)]==sha(a) and s['judgments_sources'][str(jdg)]==sha(jdg)
    assert s['refused_trials_counted_unusable']==[]
    passing={r['trial_id'] for r in records(jdg) if r['included'] is True}
    ids=[r['question_id'] for r in records(chosen)]
    assert all(r['trial_id'] in passing for r in records(chosen))
    assert len(set(ids))==len(ids)==s['n_questions_out']
    return chosen
