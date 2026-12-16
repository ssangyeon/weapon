"""Replay recorded choices with no API calls. Save a verified partial pool separately from a training mix."""
import fcntl
from collections import Counter, defaultdict
from .repeats import labels, repeated, cutoff, record_stop, POLICY
from .inputs import (EXTRA, L, M, RULES, SYSTEM, TOOLS, VERSION,
                     key, read, rows, save, sha, st, user, validate)
from .run import Judge, digest, evaluate, index
from .audit import audit


class Replay(Judge):
    def __init__(self):
        super().__init__(False)
        self.violations=Counter()
        self.causes=defaultdict(Counter)
        self.sources=Counter()
        self.judged=Counter()
        self.exclusions=Counter()
        self.used=set()
        self.holds=set()

    def check(self,kind,row):
        ident=row['question_id'] if kind=='ground' else row['trial_id']
        ck=key(self.cache[kind],kind,ident,user(kind,row))
        cached=self.cache[kind].get(ck)
        if cached is not None:
            verdict=cached
        elif ck in self.values:
            role,uid,verdict,origin=self.values[ck]
            assert role==kind and uid==ident
            if origin=='online':self.used.add(ck)
        else:
            assert ck in self.pending
            self.holds.add(ck)
            return super().check(kind,row)
        passed,origin=super().check(kind,row)
        self.judged[kind]+=1
        if not passed and kind in ('answer','reason'):
            self.causes[row['question_id']].update(labels(kind,verdict))
        if kind=='answer' and not passed:
            fails=[rule for rule in RULES if verdict[rule]=='violated']
            self.violations.update(fails)
            if not verdict['helped']:
                self.violations['unhelpful']+=1
                fails.append('unhelpful')
            if len(fails)==1:self.exclusions[fails[0]]+=1
        if kind=='reason':self.sources[verdict['source']]+=1
        return passed,origin


def verify():
    validate()
    lock=(L/'online.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (L/'verified.json').exists() and not (L/'accepted.jsonl').exists()
    stopped=(L/'stop-repeats.json').exists()
    waves,tail=cutoff() if stopped else (16,None)
    assert read(L/'policy.json')==dict(model=M,version=VERSION,rules=digest([SYSTEM,TOOLS]),
        bank=sha(st.Q),source=sha(st.BASE),extras=sha(EXTRA),recovery=sha(L/'recovered.json'),
        target=st.TARGET,seed=20261025,effort='none',max_tokens=1024,policy='first-pass-v1')
    receipt_hash=sha(L/'online.jsonl')
    order,get=index()
    judge=Replay()
    chosen={}
    counts=Counter()
    active=set(order)
    files={}
    for i in range(waves):
        path=L/f'choice-{i:02d}.jsonl'
        if not active:
            assert not path.exists()
            continue
        partial=tail is not None and i==waves-1
        if partial:
            assert tail<=active
            records=[dict(question_id=q) for q in sorted(tail)]
        else:
            records=list(rows(path))
        checked=[]
        next_set=set()
        for record in records:
            q=record['question_id']
            active.remove(q)
            row=get(q,i)
            outcome,trail=evaluate(judge,row)
            expected=dict(question_id=q,sample_idx=i,trial_id=row['trial_id'],result=outcome,trail=trail)
            if partial:checked.append(expected)
            else:assert record==expected
            counts[outcome]+=1
            if outcome=='accepted':
                assert q not in chosen
                chosen[q]=row
            elif outcome=='invalid' or outcome in ('reject_answer','reject_reason'):
                next_set.add(q)
            else:
                assert outcome=='reject_ground' or outcome.startswith('unresolved_')
        if partial:
            st.write_rows(path,checked)
            next_set.update(active)
        else:assert not active
        files[path.name]=sha(path)
        active=next_set
        print('Verified sample',i+1,'selected',len(chosen),flush=True)
    assert len(list(L.glob('choice-??.jsonl')))==len(files)
    extra={}
    if stopped:
        stops=[]
        for q in sorted(active):
            tags=repeated(judge.causes[q])
            assert tags, 'Non-repeating question still eligible. Keep the ledger frozen for review.'
            stops.append(dict(question_id=q,labels=tags))
        st.write_rows(L/'repeated.jsonl',stops)
        extra=dict(stop_policy=POLICY,waves=waves,repeated=len(stops),rejected_ground=counts['reject_ground'],
            stops=sha(L/'repeated.jsonl'),freeze=sha(L/'stop-repeats.json'))
        save(L/'incomplete.json',dict(questions=len(chosen),missing=st.TARGET-len(chosen),
             unresolved=len(judge.holds)),True)
    initial=read(L/'incomplete.json')
    assert 0<initial['questions']<st.TARGET
    assert len(chosen)==initial['questions'] and st.TARGET-len(chosen)==initial['missing']
    assert judge.holds==judge.pending and len(judge.holds)==initial['unresolved']
    assert judge.used=={k for k,v in judge.values.items() if v[-1]=='online'}
    assert len(chosen)+counts['reject_ground']+len(judge.holds)+len(active)==len(order)
    assert sha(L/'online.jsonl')==receipt_hash
    path=L/'qualified.jsonl'
    st.write_rows(path,[chosen[q] for q in sorted(chosen)])
    audit(partial=True)
    stats=dict(outcomes=dict(counts),judged=dict(judge.judged),violations=dict(judge.violations),
        sole_rejection=dict(judge.exclusions),reason_sources=dict(judge.sources),exhausted=0 if stopped else len(active))
    print(stats,flush=True)
    proof=dict(first_accepted=True,n_selected=len(chosen),target=st.TARGET,missing=initial['missing'],
        unresolved=len(judge.holds),accepted=sha(path),judgments=receipt_hash,decisions=files,
        candidates_per_question=16,questions=len(order),summary=stats,**extra)
    save(L/'qualified-proof.json',proof,True)
    info=dict(qualified=len(chosen),shortfall=initial['missing'],target=st.TARGET,
              unresolved=len(judge.holds),verified=sha(L/'qualified-proof.json'),further_spending=False)
    if stopped:
        record_stop(proof)
        info.update(repeated=len(active),rejected_ground=counts['reject_ground'])
        save(st.T/'stopped-repeated.json',info,True)
        st.status('stopped_repeated_rejections',**info)
    else:
        save(st.T/'exhausted.json',info,True)
        st.status('reserve_exhausted',**info)


if __name__=='__main__':
    verify()
