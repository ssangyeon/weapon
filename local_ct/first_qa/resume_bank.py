"""Continue the frozen Terra run, keeping the Luna-selected pairs out of the active dataset."""
from collections import Counter,defaultdict
from .inputs import C,L,M,A,EXTRA,SYSTEM,TOOLS,approved,lt,params,rows,read,save,sha,st,user,validate
from .run import Judge,Unresolved,index,digest
from .review import Review

ARCHIVE=L/'luna-review'
T=L/'terra-resume'


def body(role,row):
    req=lt.payload(params(role,user(role,row)))
    assert req['model']==M=='gpt-6.1-terra' and req['store'] is False
    assert req['reasoning']=={'effort':'none'} and req['tools'][0]['strict']
    return req


class Terra(Review):
    retry_limit=64
    folder=T
    answer_model=M
    body=staticmethod(body)


def starting_sample(history):
    if history[-1] in ('accepted','reject_ground'):return None
    # Seven earlier requests never yielded a verdict. Stay within the new 7-16 scope.
    if history[-1]=='unresolved_answer':
        assert 1<=len(history)<=6
        return 6
    assert len(history) in (6,7) and history[-1] in ('reject_answer','reject_reason','invalid')
    return len(history)


def setup():
    validate()
    T.mkdir(exist_ok=True,mode=0o700)
    proof=read(L/'qualified-proof.json')
    archive=read(ARCHIVE/'verified.json')
    assert sha(L/'qualified.jsonl')==proof['accepted'] and proof['n_selected']==616
    assert sha(ARCHIVE/'qualified.jsonl')==archive['accepted'] and archive['n_selected']==347
    assert sha(L/'online.jsonl')==proof['judgments'] and sha(ARCHIVE/'online.jsonl')==archive['judgments']
    assert archive['prior']==sha(L/'qualified-proof.json') and archive['downstream']==M
    assert read(L/'policy.json')['rules']==digest([SYSTEM,TOOLS])
    policy=dict(model=M,first_accepted=True,prior=sha(L/'qualified-proof.json'),original=616,excluded_luna=347,
                archive=sha(ARCHIVE/'verified.json'),samples=[7,16],repeat_stop=False,arm=C,target=st.TARGET,
                version='resume-terra-v1')
    save(T/'policy.json',policy,True)
    initial=list(rows(L/'qualified.jsonl'))
    st.write_rows(T/'original.jsonl',initial)
    old=Judge(False)
    order,get=index()
    prior={r['question_id']:r for r in initial}
    excluded={r['trial_id'] for r in rows(ARCHIVE/'qualified.jsonl')}
    assert len(prior)==616 and len(excluded)==347
    traces=defaultdict(list)
    for name,checksum in sorted(proof['decisions'].items()):
        assert sha(L/name)==checksum
        for r in rows(L/name):
            q=r['question_id']
            assert len(traces[q])==r['sample_idx']
            traces[q].append(r['result'])
    assert len(traces)==7494
    assert {q for q,v in traces.items() if v[-1]=='accepted'}==set(prior)
    for q,row in prior.items():assert row==get(q,row['sample_idx'])
    # Reuse only same-model, identical question-only Terra screens. No Luna answer is reused.
    ground={}
    for r in rows(ARCHIVE/'online.jsonl'):
        if r['status']=='ok' and r['role']=='ground':
            q=r['id']
            assert q not in ground and r['model']==M and r['payload']==digest(body('ground',get(q,6)))
            ground[q]=approved('ground',r['verdict'])
    assert Counter(ground.values())=={True:832,False:55}
    starts={}
    for q in order:
        i=starting_sample(traces[q])
        if i is None or ground.get(q) is False:continue
        starts[q]=i
        if q not in ground and 'reject_reason' in traces[q]:
            passed,_=old.check('ground',get(q,i))
            assert passed
            ground[q]=True
    assert Counter(starts.values())=={6:1795,7:4884}
    assert all(f'{q}__{C}__s{i}' not in excluded for q in starts for i in range(starts[q],16))
    st.write_rows(T/'starts.jsonl',[dict(question_id=q,start=i,ground=ground.get(q),
        previous=traces[q][-1]) for q,i in starts.items()])
    print('Verified active Terra baseline',len(prior),'excluded',len(excluded),'starts',
          dict(Counter(i+1 for i in starts.values())),'screened',sum(q in ground for q in starts),flush=True)
    return policy,prior,starts,ground,get,excluded


if __name__=='__main__':
    setup()
