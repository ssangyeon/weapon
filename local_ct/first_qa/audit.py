"""Check stop-on-accept and unique billing receipts without network calls."""
import json
from collections import Counter
from pathlib import Path
from .inputs import L, C, D, M, st, rows, read, sha


def audit():
    policy=read(L/'policy.json')
    assert policy['model']==M
    sent={}
    finished=set()
    usage=Counter()
    request_ids=set()
    held=set()
    for r in rows(L/'online.jsonl'):
        k=r['key']
        if r['status']=='sent':
            assert k not in sent
            sent[k]=r
            continue
        assert k in sent and k not in finished
        if r['status']=='retryable':
            del sent[k]
            continue
        assert r['payload']==sent[k]['payload'] and r['id']==sent[k]['id']
        finished.add(k)
        if r['status']!='ok':held.add(k)
        rid=r.get('response_id')
        if rid:
            assert rid not in request_ids
            request_ids.add(rid)
        u=r.get('usage') or {}
        usage['input']+=u.get('input_tokens',0)
        usage['cached']+=u.get('cache_read_input_tokens',0)
        usage['output']+=u.get('output_tokens',0)
        usage[r['role']]+=1
    usage['estimated_usd']=(usage['input']+usage['cached']*.05+5*usage['output'])/1_000_000
    last={}
    chosen={}
    checked=set()
    gates=Counter()
    visits=Counter()
    calls=Counter()
    rejected=set()
    for f in sorted(L.glob('choice-??.jsonl')):
        for r in rows(f):
            q,i=r['question_id'],r['sample_idx']
            assert i==last.get(q,-1)+1 and i<16 and q not in chosen and q not in rejected
            last[q]=i
            assert r['trial_id']==f'{q}__{C}__s{i}'
            visits[i+1]+=1
            trail=r['trail']
            assert [s[0] for s in trail]==['answer','ground','reason'][:len(trail)]
            for stage,origin,accepted in trail:
                gates[origin]+=1
                if stage=='ground':
                    if q in checked:assert accepted
                    checked.add(q)
            if r['result']=='accepted':
                assert len(trail)==3 and all(t[2] for t in trail)
                chosen[q]=r['trial_id']
            elif r['result'].startswith('reject_'):
                assert trail and not trail[-1][2] and all(t[2] for t in trail[:-1])
                assert r['result']=='reject_'+trail[-1][0]
                if r['result']=='reject_ground':rejected.add(q)
            elif r['result'].startswith('unresolved_'):
                rejected.add(q)
            else:assert r['result']=='invalid' and not trail
    assert len(chosen)==st.TARGET
    assert chosen=={r['question_id']:r['trial_id'] for r in rows(L/'accepted.jsonl')}
    used=set()
    for k in sent:
        pair=sent[k]['role'],sent[k]['id']
        assert pair not in used
        used.add(pair)
        if pair[0]!='ground':
            q,i=pair[1].rsplit('__'+C+'__s',1)
            assert int(i)<=last[q]
            if q in chosen:assert int(i)<=int(chosen[q].rsplit('__s',1)[1])
    final=read(st.T/'complete.json')
    mix=Path(final['dataset'])
    assert sha(mix)==read(L/'verified.json')['mix']==final['mix_sha256']
    assert {r['generation_trial_id'] for r in rows(mix) if r['mix_component']=='treatment'}==set(chosen.values())
    counts=Counter(int(x.rsplit('__s',1)[1])+1 for x in chosen.values())
    print(json.dumps(dict(selected=len(chosen),by_sample=counts,checked=visits,usage=usage,
         submitted=len(sent),unresolved=len(held)+len(sent.keys()-finished),mix=final['total'])))
    print("No duplicate online decisions or later candidates after acceptance.")


if __name__=='__main__':
    audit()

