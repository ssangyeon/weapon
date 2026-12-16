"""Apply unchanged question and reasoning screens to the new Luna-approved candidates only."""
import argparse,fcntl,time
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
from .inputs import L,M,st,rows,sha,save,read,approved
from .run import Unresolved
from .review_bank import R,bank,LUNA
from .review import Review


def next_choice(q,items,get,old,judge):
    trail=[]
    used=set()
    row=get(q,items[0]['sample_idx'])
    try:
        keep,source=old.check('ground',row)
        assert keep
    except Unresolved:
        used.add('ground/'+q)
        v=judge.request('ground',row)
        source='review'
        keep=approved('ground',v) if v else None
    result='no_usable_reason'
    chosen=None
    if keep is not True:
        result='ground_drop' if keep is False else 'held_ground'
    else:
        failures=Counter()
        for item in items:
            row=get(q,item['sample_idx'])
            assert row['trial_id']==item['trial_id']
            used.add('reason/'+item['trial_id'])
            v=judge.request('reason',row)
            trail.append([item['sample_idx'],v['source'] if v else None])
            if v is None:
                result='held_reason'
                break
            if approved('reason',v):
                chosen=row
                result='selected'
                break
            failures[v['source']]+=1
            if failures[v['source']]>=2:
                result='repeated_reason'
                break
    return dict(question_id=q,ground=keep,origin=source,trail=trail,result=result),chosen,used


def select(cfg,manifest,get,old,judge,workers):
    check=read(R/'answers-verified.json')
    assert check['manifest']==cfg['manifest'] and check['total']==7070
    assert check['passed_sha256']==sha(R/'passed.jsonl')
    passes=list(rows(R/'passed.jsonl'))
    assert passes==[item for item in manifest if approved('answer',judge.done['answer/'+item['trial_id']]['verdict'])]
    assert len(passes)==check['passed']
    groups=defaultdict(list)
    keys=set()
    for item in manifest:
        k='answer/'+item['trial_id']
        assert judge.done[k]['payload']==item['payload'] and judge.done[k]['model']==LUNA
        keys.add(k)
    for item in passes:
        groups[item['question_id']].append(item)
    assert len(groups)==check['questions']
    picked={}
    decisions={}
    with ThreadPoolExecutor(workers) as pool:
        tasks=[pool.submit(next_choice,q,items,get,old,judge) for q,items in groups.items()]
        for future in as_completed(tasks):
            record,row,used=future.result()
            q=record['question_id']
            assert q not in decisions and not keys&used
            keys.update(used)
            decisions[q]=record
            if row is not None:
                assert row['question_id']==q and row['sample_idx']==record['trail'][-1][0]
                picked[q]=row
    assert set(judge.done)==keys and not judge.pending
    prior=list(rows(L/'qualified.jsonl'))
    assert len(prior)==616 and not {x['question_id'] for x in prior}&set(picked)
    return [decisions[q] for q in sorted(decisions)],[picked[q] for q in sorted(picked)]


def run(paid,workers,retry_missing=False):
    assert 1<=workers<=320
    lock=(R/'review.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg,manifest,get,old=bank()
    assert not paid or not (R/'verified.json').exists()
    if paid:
        judge=Review(workers)
        if retry_missing:judge.retry_missing({'ground','reason'})
        live=select(cfg,manifest,get,old,judge,workers)
        judge.stream.close()
        judge.progress()
    judge=Review()
    decisions,picked=select(cfg,manifest,get,old,judge,16)
    if paid:assert live==(decisions,picked)
    assert not any(r['status']!='ok' for r in judge.done.values())
    assert len(judge.ids)==len(judge.done)
    usage=list(rows(R/'logs/luna-usage.jsonl'))
    assert len(usage)==len(judge.ids) and {r['id'] for r in usage}==judge.ids
    assert abs(sum(r['estimated_usd'] for r in usage)-sum(judge.costs.values()))<1e-5
    assert all(r['batch'] is False for r in usage)
    st.write_rows(R/'decisions.jsonl',decisions)
    st.write_rows(R/'qualified.jsonl',picked)
    combined=sorted([*rows(L/'qualified.jsonl'),*picked],key=lambda r:r['question_id'])
    assert len({r['question_id'] for r in combined})==len(combined)
    st.write_rows(R/'combined.jsonl',combined)
    summary=dict(retried_missing=len(judge.recovered),n_selected=len(picked),total=len(combined),shortfall=st.TARGET-len(combined),
        outcomes=dict(Counter(r['result'] for r in decisions)),counts=dict(judge.counts),
        estimated_usd={k:round(v,6) for k,v in judge.costs.items()})
    save(R/'verified.json',dict(cfg,**summary,accepted=sha(R/'qualified.jsonl'),combined=sha(R/'combined.jsonl'),
        judgments=sha(R/'online.jsonl'),decisions=sha(R/'decisions.jsonl')),True)
    if paid:
        st.status('luna_review_verified',qualified=len(combined),prior=616,additional=len(picked),
                  target=st.TARGET,further_spending=False,verified=sha(R/'verified.json'))
    print(summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--allow-paid',action='store_true')
    parser.add_argument('--workers',type=int,default=256)
    parser.add_argument('--retry-missing',action='store_true')
    args=parser.parse_args()
    run(args.allow_paid,args.workers,args.retry_missing)
