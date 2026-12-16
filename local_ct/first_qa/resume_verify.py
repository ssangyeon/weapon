"""Validate Terra-only provenance, the decision sequence, and every billable receipt offline."""
from collections import Counter
from .inputs import L,M,read,rows,save,sha,st
from .resume_bank import T,ARCHIVE,Terra
from .resume import visit


def receipt_audit(judge,used,prior_ids):
    assert set(judge.done)==used and not judge.pending
    assert all(r['status']=='ok' and r['model']==M and r['reported'].startswith(M)
               for r in judge.done.values())
    assert len(judge.ids)==len(used) and not prior_ids&judge.ids
    usage=list(rows(T/'logs/luna-usage.jsonl'))
    assert len(usage)==len(used) and {r['id'] for r in usage}==judge.ids
    assert all(not r['batch'] and r['model']==M for r in usage)
    assert abs(sum(r['estimated_usd'] for r in usage)-sum(judge.costs.values()))<1e-5
    assert sum(1 for r in rows(T/'online.jsonl') if r['status']=='ok')==len(used)


def finish(policy,prior,starts,ground,get,excluded,decisions,chosen,paid):
    ledger=sha(T/'online.jsonl')
    offline=Terra()
    checked=set()
    final=dict(prior)
    consumed=set()
    remaining=0
    for q,first in starts.items():
        known=bool(ground.get(q))
        assert q not in prior
        for i in range(first,16):
            if (q,i) not in decisions:
                assert len(chosen)==st.TARGET
                remaining+=1
                break
            row=get(q,i)
            assert row['trial_id'] not in excluded
            rec=visit(offline,row,known)
            assert rec==decisions[q,i]
            consumed.add((q,i))
            for role,origin,ok in rec['checks']:
                if origin=='reuse':
                    assert role=='ground' and known and ok
                    continue
                key=role+'/'+(q if role=='ground' else row['trial_id'])
                assert key not in checked
                checked.add(key)
            if rec['result']=='accepted':
                final[q]=row
                break
            if rec['result']=='reject_ground':break
            assert rec['result'] in ('reject_reason','reject_answer','invalid')
            if rec['result']=='reject_reason':known=True
    assert set(decisions)==consumed and final==chosen
    assert len(prior)<=len(chosen)<=st.TARGET
    assert all(chosen[q]==r for q,r in prior.items())
    assert not {r['trial_id'] for r in chosen.values()}&excluded
    previous_ids=set()
    for root in (L,ARCHIVE):
        for r in rows(root/'online.jsonl'):
            if r.get('response_id'):previous_ids.add(r['response_id'])
    receipt_audit(offline,checked,previous_ids)
    assert sha(T/'online.jsonl')==ledger
    assert sha(L/'qualified-proof.json')==policy['prior'] and sha(ARCHIVE/'verified.json')==policy['archive']
    st.write_rows(T/'decisions.jsonl',[decisions[k] for k in sorted(decisions)])
    st.write_rows(T/'qualified.jsonl',[chosen[q] for q in sorted(chosen)])
    st.write_rows(T/'additional.jsonl',[chosen[q] for q in sorted(set(chosen)-set(prior))])
    stats=dict(n_selected=len(chosen),additional=len(chosen)-len(prior),shortfall=st.TARGET-len(chosen),
               remaining=remaining,n_candidates=len(decisions),receipts=len(offline.ids),
               retried_missing=len(offline.recovered),outcomes=dict(Counter(d['result'] for d in decisions.values())),
               by_sample={str(k):n for k,n in Counter(r['sample_idx']+1 for q,r in chosen.items() if q not in prior).items()},
               estimated_usd={k:round(v,6) for k,v in offline.costs.items()})
    proof=dict(policy,**stats,judgments=ledger,accepted=sha(T/'qualified.jsonl'),
               decisions=sha(T/'decisions.jsonl'),starts=sha(T/'starts.jsonl'))
    save(T/'verified.json',proof,True)
    if paid:
        st.status('terra_resume_verified',qualified=len(chosen),original=len(prior),additional=stats['additional'],
                  target=st.TARGET,excluded_luna=347,further_spending=False,source='live-first/terra-resume/qualified.jsonl',
                  verified=sha(T/'verified.json'))
    print('Audited',stats,flush=True)
