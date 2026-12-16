"""While other batches drain, resolve the disjoint pilot using its cached answer judgments."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
import fcntl
from .run import validate, C, L, st, sha, read, rows, evaluate, user, key, Judge, provider, D


def main():
    validate()
    lock=(L/'online.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (L/'recovered.json').exists():return
    files={f.stem:sha(f) for f in L.glob('luna_*.json') if read(f)['report']['kind']=='ground'}
    assert len(files)==1
    provider.require_key()
    judge=Judge(True,recovery=dict(sources=files))
    ids={r['question_id'] for r in rows(st.steps(st.P/'pilot')/st.S7/C/'answers.jsonl')}
    groups=defaultdict(dict)
    for row in rows(st.BASE):
        q=row['question_id']
        if q not in ids:continue
        k=key(judge.cache['answer'],'answer',row['trial_id'],user('answer',row))
        assert judge.cache['answer'].get(k) is not None
        groups[q][row['sample_idx']]=row
    assert len(groups)==len(ids)==104 and all(set(g)=={0,1} for g in groups.values())
    def check(q):
        for i in (0,1):
            verdict,trail=evaluate(judge,groups[q][i])
            if verdict=='accepted':return 'accepted_'+str(i+1)
            if verdict=='reject_ground' or verdict.startswith('unresolved'):return verdict
        return 'rejected'
    with ThreadPoolExecutor(24) as pool:
        results=Counter(pool.map(check,sorted(ids)))
    judge.stream.close()
    print('pilot checked',dict(results),'online',dict(judge.totals))


if __name__=='__main__':
    main()

