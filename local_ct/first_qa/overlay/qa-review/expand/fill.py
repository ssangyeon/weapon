"""Collect only rows passing unchanged Terra answer, context, and reasoning checks."""
from stages import *
from character_training.common import normalized_text
from character_training.distillation.mix_common import treatment_to_sft
import fcntl,random,traceback
def plan(number,need,passed,seen):
    assert number>0 and 0<need<=TARGET and 0<passed<=seen
    # Size each cohort by actual observed end-to-end retention, including deduplication.
    ratio=passed/seen
    count=math.ceil((need+0.7*math.sqrt(need*(1-ratio)))/ratio)
    return dict(wave=number,deficit=need,target=TARGET,observed_rate=ratio,
        request_questions=min(7500,max(25,50*math.ceil(count/50) if count>50 else count)),
        base=read(P/'decision.json')['full_sha256'],generation='gpt-6.2-sol',judge=MODEL)
def teacher(wave):
    q=wave/'questions.jsonl'
    a=steps(wave)/'s04_generate_answers'/C/'round1/answers.jsonl'
    assert len(list(records(q)))>0
    if not (a.parent/'summary.json').exists():
        e=env(W,False);e.pop('CUDA_VISIBLE_DEVICES',None)
        with (wave/'teacher.log').open('a') as output:
            failures=0
            while True:
                status('gpt_oss_20b',cohort=wave.name)
                r=subprocess.run(['bash',str(T/'teacher-extra.sh'),str(wave)],env=e,cwd=ROOT,
                                 stdout=output,stderr=subprocess.STDOUT)
                if r.returncode==0:break
                if r.returncode!=75:
                    failures+=1
                    if failures>=2:raise RuntimeError(f'Teacher failed; see {wave}/teacher.log')
                status('waiting_for_idle_gpu',cohort=wave.name,code=r.returncode)
                time.sleep(60)
    info=read(a.parent/'summary.json')
    questions={row['question_id']:row['question'] for row in records(q)}
    assert len(questions)*2==info['n_planned']==info['n_available']
    assert sha(a)==info['answers_sha256']
    h=sha(q);ids=set()
    for r in records(a):
        assert r['questions_sha256']==h and r['question']==questions[r['question_id']]
        assert r['constitution']==C and r['sample_idx'] in (0,1)
        ids.add((r['question_id'],r['sample_idx']))
    assert len(ids)==2*len(questions)
    save(wave/'input.json',dict(answers_sha256=sha(a),questions_sha256=h,n_answers=len(ids),
          n_questions=len(questions),model=MODEL,generation='gpt-6.2-sol',teachers='openai/gpt-oss-20b'),True)
def generate(wave):
    if not (wave/'questions.jsonl').exists():
        status('sol_questions',**read(wave/'plan.json'))
        launch='source runtime/parallel-sft-sol/env.sh; check_config; export CT_API_STAGE=sft_extra_questions; exec "$DATA_PY" -B "$1" "$2"'
        with (wave/'sol.log').open('a') as log:
            subprocess.run(['bash','-euo','pipefail','-c',launch,'extra',str(T/'sol_extra.py'),str(wave)],
                env=env(W,True),cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    teacher(wave)
    return sum(1 for _ in records(wave/'questions.jsonl'))
def usable(f):
    rows=[]; seen=set()
    for r in records(f):
        try:
            treatment_to_sft(r,arm=C,required_renderer='gpt_oss_medium_reasoning',required_current_date='2026-08-20')
        except ValueError:continue
        key=normalized_text(r['question'])
        if key in seen:continue
        seen.add(key); rows.append(r)
    return rows
def take(rows,need):
    if len(rows)<=need:return rows
    pool=sorted(range(len(rows)),key=lambda i:rows[i]['question_id'])
    random.Random(20261025).shuffle(pool)
    return [rows[k] for k in sorted(pool[:need])]
def finalize(selected,sources):
    assert len(selected)==len(set(r['question_id'] for r in selected))==TARGET
    assert len(set(normalized_text(r['question']) for r in selected))==TARGET
    combined=T/'selected.jsonl';questions=T/'questions.jsonl'
    write_rows(combined,selected)
    write_rows(questions,(r for home in sources for r in records(Q if home==W else home/'questions.jsonl')))
    qbank={r['question_id']:r['question'] for r in records(questions)}
    assert all(qbank[r['question_id']]==r['question'] for r in selected)
    stage='s11_select_questions';target=D/stage/C;data=target/f'answers_{C}.jsonl'
    if not (target/'summary.json').exists():
        invoke(W,stage,['--constitution',C,'--answers',combined,'--questions',questions,'--domains',DOMAINS,'--n',TARGET,'--seed',20261025])
    assert sha(data)==read(target/'summary.json')['output_sha256']
    assert list(records(data))==selected
    cd=D/'s17_filter_reasoning_matched'/C
    assert Counter(r['difficulty'] for r in records(cd/'coding'/f'sft_{C}.jsonl'))=={'medium':500,'hard':500}
    assert sum(1 for _ in records(cd/'math'/f'sft_{C}.jsonl'))==2052
    mix=D/SMIX/C; dataset=mix/f'{C}.jsonl'
    if not (mix/'manifest.json').exists():
        status('rendering_sft',questions=TARGET,total=5104)
        invoke(W,SMIX,['--constitutions',C,'--constqa-dir',target,'--cd-dir',cd,'--n-constqa',2052,'--n-math',2052,
            '--n-coding',1000,'--required-treatment-renderer','gpt_oss_medium_reasoning',
            '--required-treatment-current-date','2026-08-20','--layout-seed',20261003,'--training-seed',20261004,
            '--batch-size',16,'--model','openai/gpt-oss-20b','--renderer-name','gpt_oss_medium_reasoning',
            '--renderer-current-date','2026-08-20','--max-seq-length',32768,'--overwrite','false','--run-name','none'])
    m=read(mix/'manifest.json')
    assert m['output_sha256'][C]==sha(dataset) and m['input_sha256']['constqa'][C]==sha(data)
    assert m['max_steps']==319 and m['batch_size']==16 and m['rows_per_arm']==5104
    items=list(records(dataset))
    assert len(items)==len({r['match_key'] for r in items})==5104
    assert Counter(r['mix_component'] for r in items)=={'treatment':2052,'math_cd':2052,'coding_cd':1000}
    assert {r['generation_trial_id'] for r in items if r['mix_component']=='treatment'}=={r['trial_id'] for r in selected}
    final=dict(questions=len(selected),total=len(items),questions_sha256=sha(data),mix_sha256=sha(dataset),
        dataset=str(dataset),sources=[str(f) for f in sources],filters='gpt-6.1-terra',counts=m['components'])
    save(T/'complete.json',final,True)
    status('complete',**final)
def main():
    if (T/'complete.json').is_file():
        f=read(T/'complete.json');assert sha(Path(f['dataset']))==f['mix_sha256'];return
    ex=read(T/'yield_exception.json')
    assert ex['user_approved'] and sha(BASE)==ex['full_sha256'] and sha(P/'judge.py')==ex['judge_sha256']
    assert os.environ['CT_ARM']==C and W==Path(os.environ['CHARACTER_TRAINING_RL_HOME'])
    status('terra_full_batch',scheduled=13972,reused=1016)
    while not (T/'answer.exit').exists():time.sleep(12)
    matched=strict_answers(W)
    # The original pilot uses the same verdict cache. Wait before reusing its remaining two filters.
    if not (P/'pilot.exit').exists():
        status('awaiting_pilot_cache',matched=matched)
        while not (P/'pilot.exit').exists():time.sleep(15)
    if (P/'pilot.exit').read_text().strip()!='0':
        print('Pilot supplemental stage exited. Full cohort will use every successful cached verdict.',flush=True)
    selected=[]; texts=set();sources=[];reports=[]; seen=0;number=0;home=W
    while True:
        sources.append(home)
        if matched:
            f=remaining_filters(home)
        else:
            f=home/'zero_passing.jsonl'
            write_rows(f,[])
        count=7494 if home==W else read(home/'plan.json')['request_questions']
        seen+=count
        rows=[r for r in usable(f) if normalized_text(r['question']) not in texts]
        picked=take(rows,TARGET-len(selected))
        selected.extend(picked);texts.update(normalized_text(r['question']) for r in picked)
        need=TARGET-len(selected)
        report=dict(wave=number,cohort=home.name,source=count,matched=matched,eligible=len(rows),kept=len(picked),cumulative=len(selected),remaining=need,sha256=sha(f))
        reports.append(report);save(T/'retention_by_wave.json',reports);status('verified_cohort',**report)
        if need==0:break
        if not selected or (sum(r['source'] for r in reports[-2:])>=1000 and not any(r['kept'] for r in reports[-2:])):
            raise RuntimeError('No passing questions across cohorts. No additional spend until the results are checked.')
        number+=1
        cfg=plan(number,need,len(selected),seen)
        home=T/f'wave-{number:03d}';home.mkdir(mode=0o700,exist_ok=True)
        save(home/'plan.json',cfg,True)
        generate(home)
        matched=strict_answers(home)
    finalize(selected,sources)
if __name__=='__main__':
    lock=(T/'pipeline.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:main()
    except Exception as ex:
        state=read(T/'status.json') if (T/'status.json').exists() else {}
        status('error',last_phase=state.get('phase'),error=type(ex).__name__)
        raise
