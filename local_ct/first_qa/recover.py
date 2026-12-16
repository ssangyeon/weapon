"""Recover only submitted SFT judgments. No POST, create, or resubmission path."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import json
import re
import time
from .inputs import (st, lb, C, M, J, B, G, L, D, validate, caches, key, params, parse,
                     rows, user, read, save, sha)


def load_requests(kind):
    if kind=='answer':
        for r,entry in zip(rows(st.BASE),rows(J/'resolved_requests.jsonl'),strict=True):
            assert r['structurally_valid'] and r['trial_id']==entry['trial_id']
            assert r['constitution']==C and user(kind,r)==entry['judge_user']
            yield r['trial_id'],entry['judge_user']
    else:
        items=sorted(rows(st.steps(st.P/'pilot')/st.S7/C/'answers.jsonl'),key=lambda r:r['question_id'])
        for r in items:yield r['question_id'],user(kind,r)


def freeze():
    cache=caches()
    tasks=[]
    for kind,where,num,existing in [('answer',J,13972,1016),('ground',G,104,0)]:
        original=L/(kind+'-mapping.json')
        requested=list(load_requests(kind))
        by_id=dict(requested)
        assert len(by_id)==len(requested)==num+existing
        if original.exists():
            mapping=read(original)
        else:
            mapping=[[ident,key(cache[kind],kind,ident,u)] for ident,u in requested]
            mapping=[m for m in mapping if cache[kind].get(m[1]) is None]
        assert len(mapping)==num==len({m[0] for m in mapping})
        for ident,index in mapping:
            assert index==key(cache[kind],kind,ident,by_id[ident])
        receipts=re.findall(r"Submitted batch (luna_[a-f0-9]{64}) with (\d+) requests",(where/'batch.log').read_text())
        covered=[]
        for bid,count in receipts:
            state=read(B/(bid+'.json'))
            assert state['model']==M and len(state['parts'])==1
            part=state['parts'][0];cids=part['ids']
            assert len(cids)==int(count)
            covered.extend(cids)
            chunk=[dict(custom_id=cid,params=params(kind,by_id[mapping[int(cid)][0]])) for cid in cids]
            with ExitStack() as stack:
                check,plan,_=lb._files(chunk,stack)
                assert check==bid and plan['parts'][0]['ids']==cids, 'Submitted request mismatch'
            tasks.append((kind,bid,part,mapping))
        assert covered==list(map(str,range(num)))
        save(original,mapping,True)
        print('Verified mapping and payloads',kind,len(mapping),'cached before submit',existing,flush=True)
    return tasks


def retrieve(t):
    kind,bid,part,mapping=t
    out=L/(bid+'.json')
    if out.is_file():return read(out)['report']
    with lb._client() as client:
        _,parts=lb._status(client,bid)
    batch=parts[0][1]
    c=batch['request_counts']
    incomplete=dict(status=batch['status'],kind=kind,total=len(part['ids']),completed=c['completed'])
    if batch['status'] not in lb.TERMINAL or (c['completed'] and not batch.get('output_file_id')):
        return incomplete
    verdicts={}
    types=Counter()
    seen=set()
    for result in lb.LunaBatches().results(bid):
        cid=result.custom_id
        assert cid not in seen and cid in part['ids']
        seen.add(cid)
        item=result.result
        types[item.type]+=1
        if item.type!='succeeded':continue
        v=parse(kind,item.message)
        if v is None:
            types['invalid']+=1
            continue
        ident,k=mapping[int(cid)]
        verdicts[ident]=[k,v]
    assert seen==set(part['ids'])
    if types['succeeded']<c['completed']:
        raise RuntimeError(f"Incorrect number of completed responses for {kind}: {types} vs {c}")
    report=dict(**incomplete,recovered=len(verdicts),counts=dict(types))
    save(out,dict(report=report,verdicts=verdicts),True)
    return report


def main(read_only=False):
    validate()
    lock=(L/'recover.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    tasks=freeze()
    if read_only:return
    import os
    os.environ['CT_ALLOW_BILLING']='1'
    while True:
        with ThreadPoolExecutor(8) as pool:
            state=list(pool.map(retrieve,tasks))
        save(L/'batches.json',state)
        print(time.strftime('%T'),Counter(r['status'] for r in state),sum(r.get('recovered',0) for r in state),flush=True)
        if all('recovered' in r for r in state):break
        time.sleep(12)
    totals=Counter()
    codes={}
    for kind,bid,part,mapping in tasks:
        data=read(L/(bid+'.json'))
        for ident,(k,v) in data['verdicts'].items():
            assert k not in codes
            codes[k]=v
        totals[kind]+=len(data['verdicts'])
    report=dict(recovered=dict(totals),sources={bid:sha(L/(bid+'.json')) for _,bid,_,_ in tasks})
    save(L/'recovered.json',report,True)
    print("Recovered",totals,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    main(p.parse_args().check)

