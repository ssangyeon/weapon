"""Freeze a drained ledger, without sending or re-judging any request."""
import fcntl
from collections import Counter
import time
from .inputs import L, C, RULES, read, rows, save, sha, st

POLICY='repeated_label_v1'


def labels(kind,verdict):
    """A label must recur on two distinct candidates for the same question."""
    if kind=='answer':
        result={k for k in RULES if verdict[k]=='violated'}
        if not verdict['helped']:result.add('unhelpful')
        return result
    if kind=='reason':
        assert verdict['source'] in ('both','outside_policy')
        return {verdict['source']}
    raise ValueError(kind)


def repeated(counter):
    return {k:n for k,n in sorted(counter.items()) if n>=2}


def ledger():
    sent=set()
    pending=set()
    confirmed=set()
    held=set()
    samples=set()
    for r in rows(L/'online.jsonl'):
        k=r['key']
        if r['status']=='sent':
            assert k not in sent
            sent.add(k)
            pending.add(k)
            if r['role']=='answer':
                q,i=r['id'].rsplit('__'+C+'__s',1)
                samples.add((q,int(i)))
        elif r['status']=='ok':
            pending.remove(k)
            confirmed.add(k)
        elif r['status']=='unresolved':
            pending.remove(k)
            held.add(k)
        else:
            raise ValueError('Unexpected receipt status')
    assert not pending
    return samples,dict(submitted=len(sent),confirmed=len(confirmed),unresolved=len(held))


def snapshot(waves,files,counts):
    return dict(stop_policy=POLICY,min_count=2,nonconsecutive=True,include_unhelpful=True,
        combine_external=False,can_send=False,judgments=sha(L/'online.jsonl'),waves=waves,
        complete_files=files,policy=sha(L/'policy.json'),**counts)


def freeze():
    lock=(L/'online.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (L/'stop-repeats.json').exists():return
    assert not (L/'accepted.jsonl').exists() and not (L/'qualified-proof.json').exists()
    samples,counts=ledger()
    files={p.name:sha(p) for p in sorted(L.glob('choice-??.jsonl'))}
    waves=max(i for q,i in samples)+1
    assert 2<=waves<=16 and len(files) in (waves-1,waves)
    save(L/'stop-repeats.json',snapshot(waves,files,counts),True)
    st.status('frozen_repeated_rejections',further_spending=False,**counts)


def cutoff():
    samples,counts=ledger()
    frozen=read(L/'stop-repeats.json')
    waves=frozen['waves']
    n=len(frozen['complete_files'])
    assert 2<=waves<=16 and n in (waves-1,waves)
    files={f'choice-{i:02d}.jsonl':sha(L/f'choice-{i:02d}.jsonl') for i in range(n)}
    assert snapshot(waves,files,counts)==frozen
    assert max(i for q,i in samples)+1==waves
    tail={q for q,i in samples if i==waves-1} if n<waves else None
    return waves,tail



def record_stop(proof):
    """Keep the interrupted worker's progress and write an up-to-date summary."""
    assert proof['freeze']==sha(L/'stop-repeats.json') and proof['judgments']==sha(L/'online.jsonl')
    current=L/'progress.json'
    if current.exists() and not (L/'progress-at-stop.json').exists():
        save(L/'progress-at-stop.json',read(current),True)
    counts=Counter(r['role'] if r['status']=='ok' else 'unresolved'
                   for r in rows(L/'online.jsonl') if r['status'] in ('ok','unresolved'))
    picks=Counter(r['sample_idx']+1 for r in rows(L/'qualified.jsonl'))
    outcomes=proof['summary']['outcomes']
    save(current,dict(time=time.strftime('%F %T'),sample=proof['waves'],selected=proof['n_selected'],
        target=proof['target'],decisions=sum(outcomes.values()),outcomes=outcomes,online=dict(counts),
        unresolved=proof['unresolved'],picked_by_sample=dict(picks),phase='stopped_repeated_rejections',
        repeated=proof['repeated'],missing=proof['missing'],further_spending=False))


if __name__=='__main__':
    freeze()
