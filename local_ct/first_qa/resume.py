"""Original first-pass rule for the remaining Terra answers. No new questions or training."""
from collections import Counter,deque
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import argparse,fcntl,time
from .inputs import M,approved,rows,read,save,sha,st
from .run import valid_row
from .resume_bank import T,Terra,setup


def visit(judge,row,known):
    trial=row['trial_id']
    record=dict(question_id=row['question_id'],sample_idx=row['sample_idx'],trial_id=trial,checks=[])
    def end(result):
        record['result']=result
        return record
    if not valid_row(row):return end('invalid')
    for role in ('answer','ground','reason'):
        if role=='ground' and known:
            record['checks'].append([role,'reuse',True])
            continue
        verdict=judge.request(role,row)
        if verdict is None:return end('held_'+role)
        keep=approved(role,verdict)
        record['checks'].append([role,'online',keep])
        if not keep:return end('reject_'+role)
    return end('accepted')


def process(judge,workers,prior,starts,ground,get,excluded,live):
    chosen=dict(prior)
    screened={q for q in starts if ground.get(q)}
    todo=deque(sorted(starts.items(),key=lambda item:item[1]))
    running={}
    counts=Counter()
    tried=Counter()
    decisions={}
    last=time.monotonic()
    def snapshot():
        state=dict(time=time.strftime('%F %T'),model=M,original=len(prior),excluded_luna=347,
            selected=len(chosen),additional=len(chosen)-len(prior),target=st.TARGET,
            candidates=len(decisions),outcomes=dict(counts),by_sample=dict(tried),
            active=len(running),waiting=len(todo),estimated_usd=round(sum(judge.costs.copy().values()),5))
        if live:save(T/'state.json',state)
        print(state,flush=True)
    with ThreadPoolExecutor(workers) as pool:
        while todo or running:
            while todo and len(running)<min(workers,st.TARGET-len(chosen)):
                q,i=todo.popleft()
                assert q not in chosen and starts[q]<=i<16 and (q,i) not in decisions
                row=get(q,i)
                assert row['trial_id'] not in excluded
                running[pool.submit(visit,judge,row,q in screened)]=(q,i,row)
            if not running:break
            completed,_=wait(running,timeout=3,return_when=FIRST_COMPLETED)
            for task in completed:
                q,i,row=running.pop(task)
                record=task.result()
                result=record['result']
                decisions[q,i]=record
                counts[result]+=1
                tried[i+1]+=1
                if result=='accepted':
                    chosen[q]=row
                elif result in ('reject_answer','reject_reason','invalid'):
                    if result=='reject_reason':screened.add(q)
                    if i<15:todo.append((q,i+1))
                else:assert result=='reject_ground' or result.startswith('held_')
            if time.monotonic()-last>=12:
                snapshot()
                last=time.monotonic()
    snapshot()
    assert not todo or len(chosen)==st.TARGET
    return decisions,chosen


def run(paid,workers,retry):
    assert 1<=workers<=640
    T.mkdir(exist_ok=True,mode=0o700)
    lock=(T/'resume.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (T/'stopped.json').exists():
        if paid:raise RuntimeError('Stopped by user. The paid runner is disabled.')
        from .resume_snapshot import snapshot
        snapshot()
        return
    assert not paid or not (T/'verified.json').exists()
    policy,prior,starts,ground,get,excluded=setup()
    if not paid and (T/'verified.json').exists():
        proof=read(T/'verified.json')
        assert proof['judgments']==sha(T/'online.jsonl') and proof['accepted']==sha(T/'qualified.jsonl')
        assert proof['decisions']==sha(T/'decisions.jsonl')
        traced={(r['question_id'],r['sample_idx']):r for r in rows(T/'decisions.jsonl')}
        selected={r['question_id']:r for r in rows(T/'qualified.jsonl')}
        assert len(traced)==proof['n_candidates'] and len(selected)==proof['n_selected']
        from .resume_verify import finish
        finish(policy,prior,starts,ground,get,excluded,traced,selected,False)
        return
    judge=Terra(workers if paid else 0)
    if retry:judge.retry_missing({'answer','reason','ground'})
    if paid:
        st.status('terra_resume_7_16',qualified=len(prior),excluded_luna=347,source='live-first/terra-resume/original.jsonl',
                  target=st.TARGET,detail='live-first/terra-resume/state.json')
    decisions,chosen=process(judge,workers if paid else 16,prior,starts,ground,get,excluded,paid)
    if judge.stream:
        judge.stream.close()
        judge.progress()
    if judge.pending or any(r['status']!='ok' for r in judge.done.values()):
        raise RuntimeError('Unconfirmed receipts require reconciliation before publication')
    from .resume_verify import finish
    finish(policy,prior,starts,ground,get,excluded,decisions,chosen,paid)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--allow-paid',action='store_true')
    parser.add_argument('--retry-missing',action='store_true')
    parser.add_argument('--workers',type=int,default=640)
    args=parser.parse_args()
    run(args.allow_paid,args.workers,args.retry_missing)
