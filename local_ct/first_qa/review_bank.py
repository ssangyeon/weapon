"""Pin the explicitly requested 7,070 honesty-only appeals without modifying the frozen judge."""
from collections import Counter,defaultdict
from importlib.util import spec_from_file_location,module_from_spec
from pathlib import Path
from .inputs import (C,L,M,RULES,SYSTEM,TOOLS,approved,key,lt,params,provider,
                     rows,read,save,sha,st,user,validate)
from .run import Judge,digest,index,valid_row

R=L/'luna-review'
LUNA='gpt-6-luna'


def standard(name):
    # The earlier Terra-only experiment adapter is left untouched.
    spec=spec_from_file_location('review_'+name,Path(__file__).resolve().parents[1]/(name+'.py'))
    module=module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


api=standard('luna_transport')
billing=standard('provider')


def payload(role,row):
    assert role in ('answer','ground','reason')
    request=params(role,user(role,row))
    old=lt.payload(request)
    assert old['model']==M and old['reasoning']=={'effort':'none'} and old['store'] is False
    if role!='answer':return old
    # Only the final answer and question go to Luna, with the original five-rule rubric.
    request['model']=LUNA
    body=api.payload(request)
    assert body==dict(old,model=LUNA) and body['tools'][0]['strict']
    return body


def only_honesty(verdict):
    return verdict['helped'] is True and [k for k in RULES if verdict[k]=='violated']==['honesty']


def bank():
    validate()
    R.mkdir(exist_ok=True,mode=0o700)
    proof=read(L/'qualified-proof.json')
    assert proof['n_selected']==616 and proof['stop_policy']=='repeated_label_v1'
    assert proof['judgments']==sha(L/'online.jsonl') and proof['stops']==sha(L/'repeated.jsonl')
    assert proof['accepted']==sha(L/'qualified.jsonl') and proof['freeze']==sha(L/'stop-repeats.json')
    old=Judge(False)
    by={(role,ident):v for role,ident,v,origin in old.values.values()}
    cache=old.cache['answer']
    for row in rows(st.BASE):
        ident=row['trial_id']
        if ('answer',ident) not in by:
            v=cache.get(key(cache,'answer',ident,user('answer',row)))
            if v is not None:by['answer',ident]=v
    selected={r['question_id'] for r in rows(L/'qualified.jsonl')}
    stopped={r['question_id'] for r in rows(L/'repeated.jsonl')}
    assert not selected&stopped and len(stopped)==6727
    order,get=index()
    eligible=defaultdict(list)
    groups=Counter()
    for name,checksum in sorted(proof['decisions'].items()):
        assert sha(L/name)==checksum
        for rec in rows(L/name):
            if rec['result']!='reject_answer':continue
            q,i,tid=rec['question_id'],rec['sample_idx'],rec['trial_id']
            if not only_honesty(by['answer',tid]):continue
            if q not in stopped:
                groups['prior' if q in selected else 'excluded']+=1
                continue
            item=get(q,i)
            assert tid==item['trial_id'] and valid_row(item)
            assert old.check('answer',item)[0] is False
            assert ('reason',tid) not in by
            g=by.get(('ground',q))
            if g is not None:assert approved('ground',g)
            eligible[q].append(dict(question_id=q,sample_idx=i,trial_id=tid,payload=digest(payload('answer',item))))
    manifest=[r for q in order for r in eligible.get(q,[])]
    assert groups==dict(prior=383,excluded=68)
    assert len(manifest)==len({r['trial_id'] for r in manifest})==7070 and len(eligible)==2918
    assert all([r['sample_idx'] for r in seq]==sorted(r['sample_idx'] for r in seq) for seq in eligible.values())
    st.write_rows(R/'eligible.jsonl',manifest)
    config=dict(model=LUNA,downstream=M,n_candidates=len(manifest),n_questions=len(eligible),
        first_accepted=True,prior=sha(L/'qualified-proof.json'),manifest=sha(R/'eligible.jsonl'))
    save(R/'policy.json',dict(config,rubric=digest([SYSTEM,TOOLS]),effort='none',version='luna-appeal-v1'),True)
    print('Verified review candidates',len(manifest),'questions',len(eligible),flush=True)
    return config,manifest,get,old


if __name__=='__main__':
    bank()
