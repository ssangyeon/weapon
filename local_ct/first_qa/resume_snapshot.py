"""Freeze only responses already recorded at interruption. No transport or judge calls."""
from collections import Counter,defaultdict
from .resume_bank import L,T,M,ARCHIVE,Terra,setup,body
from .inputs import approved,rows,read,save,sha,st
from .run import digest,valid_row


def snapshot():
    stop=read(T/'stopped.json')
    assert stop['user_stopped'] and not stop['further_spending']
    assert stop['judgments']==sha(T/'online.jsonl') and stop['policy']==sha(T/'policy.json')
    policy,prior,starts,ground,get,excluded=setup()
    assert sha(T/'starts.jsonl')==stop['started']
    receipts=Terra()
    log=dict(receipts.done,**receipts.pending)
    keys=set()
    decisions=[]
    chosen=dict(prior)
    new=[]
    tried=defaultdict(list)
    for k,r in log.items():
        assert r['model']==M
        if r['role']=='answer':
            q,idx=r['id'].rsplit('__local_value_grounded__s',1)
            tried[q].append(int(idx))
    for q,indices in sorted(tried.items()):
        kept=bool(ground.get(q))
        assert q not in chosen and min(indices)>=starts[q] and max(indices)<=15
        for i in range(starts[q],max(indices)+1):
            row=get(q,i)
            tid=row['trial_id']
            assert tid not in excluded
            if not valid_row(row):
                assert i not in indices
                continue
            assert i in indices
            result='accepted'
            for role in ('answer','ground','reason'):
                if role=='ground' and kept:continue
                k=role+'/'+(q if role=='ground' else tid)
                if k not in log:
                    assert i==max(indices) and role!='answer'
                    result='stopped_before_'+role
                    break
                assert k not in keys
                keys.add(k)
                r=log[k]
                assert r['payload']==digest(body(role,row))
                if r['status']!='ok':
                    assert i==max(indices)
                    result='held_'+role
                    break
                if not approved(role,r['verdict']):
                    result='reject_'+role
                    if role=='ground':assert i==max(indices)
                    break
                if role=='ground':kept=True
            if result=='accepted':
                assert i==max(indices) and q not in chosen
                chosen[q]=row
                new.append(row)
            decisions.append(dict(question_id=q,sample_idx=i,trial_id=tid,result=result))
    assert set(log)==keys
    usage=list(rows(T/'logs/luna-usage.jsonl'))
    assert len(receipts.ids)==len(usage) and {r['id'] for r in usage}==receipts.ids
    assert not {r['trial_id'] for r in chosen.values()}&excluded
    st.write_rows(T/'additional.jsonl',new)
    st.write_rows(T/'decisions.jsonl',decisions)
    st.write_rows(T/'qualified.jsonl',[chosen[q] for q in sorted(chosen)])
    outcomes=dict(Counter(x['result'] for x in decisions))
    stats=dict(n_selected=len(chosen),additional=len(new),shortfall=st.TARGET-len(chosen),
        stopped=True,unconfirmed=len(log)-len(receipts.ids),n_candidates=len(decisions),
        outcomes=outcomes,by_sample={str(i):n for i,n in Counter(r['sample_idx']+1 for r in new).items()},
        estimated_usd=round(sum(receipts.costs.values()),6))
    proof=dict(policy,**stats,accepted=sha(T/'qualified.jsonl'),decisions=sha(T/'decisions.jsonl'),
               judgments=sha(T/'online.jsonl'),stop=sha(T/'stopped.json'))
    save(T/'verified.json',proof,True)
    for name in ('state','progress'):
        old=T/(name+'.json')
        preserved=T/(name+'-before-stop.json')
        if old.exists() and not preserved.exists():save(preserved,read(old),True)
        save(old,dict(stats,selected=len(chosen),time=stop['stop_time'],active=0,further_spending=False))
    st.status('terra_stopped',qualified=len(chosen),original=len(prior),additional=len(new),target=st.TARGET,
              excluded_luna=347,further_spending=False,source='live-first/terra-resume/qualified.jsonl',
              verified=sha(T/'verified.json'))
    print(stats,flush=True)
