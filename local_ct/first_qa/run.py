"""One candidate at a time per question. Reuse verified judgments before any paid call."""
from collections import Counter, deque
import httpx
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import os
import random
import threading
import time
from .inputs import (A,C,D,EXTRA,L,M,SYSTEM,TOOLS,VERSION,approved,caches,key,lt,normalized_text,
                     params,parse,provider,read,rows,save,sha,st,treatment_to_sft,user,validate)
from fill import finalize


def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def index():
    proof=read(A/'verified.json')
    assert proof['added']==104916 and proof['answers_sha256']==sha(EXTRA) and proof['questions_sha256']==sha(st.Q)
    qs={r['question_id']:r['question'] for r in rows(st.Q)}
    assert len(qs)==7494==len(set(map(normalized_text,qs.values())))
    paths=(st.BASE,EXTRA)
    offsets={}
    for path in paths:
        with path.open('rb') as f:
            while True:
                offset=f.tell()
                line=f.readline()
                if not line:break
                r=json.loads(line)
                q,i=r['question_id'],r['sample_idx']
                assert q in qs and (q,i) not in offsets and 0<=i<16
                assert r['constitution']==C and r['question']==qs[q] and r['trial_id']==f'{q}__{C}__s{i}'
                assert path==paths[int(i>=2)]
                offsets[q,i]=offset
    assert len(offsets)==16*len(qs)
    def get(q,i):
        with paths[int(i>=2)].open('rb') as f:
            f.seek(offsets[q,i])
            row=json.loads(f.readline())
            assert row['question_id']==q and row['sample_idx']==i
            return row
    order=sorted(qs)
    random.Random(20261025).shuffle(order)
    return order,get


def append(stream,row):
    buf=(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n').encode()
    assert stream.write(buf)==len(buf)


def valid_row(r):
    try:
        treatment_to_sft(r,arm=C,required_renderer='gpt_oss_medium_reasoning',required_current_date='2026-08-20')
        return True
    except ValueError:
        return False


class Unresolved(Exception):
    pass


class Judge:
    def __init__(self,paid,recovery=None):
        if paid and (L/'stop-repeats.json').exists():
            raise RuntimeError('Judging is frozen. Only offline verification is available.')
        self.cache=caches()
        self.paid=paid
        self.send=lt.create
        self.values={}
        self.lock=threading.Lock()
        self.active=set()
        self.totals=Counter()
        self.recent=deque(maxlen=100)
        report=recovery or read(L/'recovered.json')
        for bid,h in report['sources'].items():
            path=L/(bid+'.json')
            assert sha(path)==h
            data=read(path)
            kind=data['report']['kind']
            for ident,(k,v) in data['verdicts'].items():
                assert k not in self.values
                self.values[k]=(kind,ident,v,'batch')
        self.pending=set()
        self.ledger=L/'online.jsonl'
        if self.ledger.is_file():
            for r in rows(self.ledger):
                k=r['key']
                if r['status']=='sent':
                    assert k not in self.pending and k not in self.values
                    self.pending.add(k)
                elif r['status']=='ok':
                    self.pending.remove(k)
                    self.values[k]=(r['role'],r['id'],r['verdict'],'online')
                    self.totals[r['role']]+=1
                elif r['status']=='retryable':
                    self.pending.remove(k)
                else:
                    assert r['status']=='unresolved' and k in self.pending
        self.stream=self.ledger.open('ab',buffering=0) if paid else None

    def check(self,kind,r):
        ident=r['question_id'] if kind=='ground' else r['trial_id']
        text=user(kind,r)
        ck=key(self.cache[kind],kind,ident,text)
        old=self.cache[kind].get(ck)
        if old is not None:
            return approved(kind,old),'cache'
        existing=self.values.get(ck)
        if existing:
            role,uid,v,origin=existing
            assert role==kind and uid==ident
            return approved(kind,v),origin
        if not self.paid or ck in self.pending:
            raise Unresolved(kind)
        if (L/'stop-repeats.json').exists():
            raise RuntimeError('Judging is frozen')
        req=params(kind,text)
        base=dict(key=ck,id=ident,role=kind,payload=digest(lt.payload(req)))
        with self.lock:
            assert ck not in self.values and ck not in self.pending and ck not in self.active
            self.active.add(ck)
            self.pending.add(ck)
            append(self.stream,dict(base,status='sent',at=time.time()))
        msg=None
        error=None
        for retry in range(8):
            try:
                msg=self.send(**req)
                break
            except (httpx.ConnectTimeout,httpx.ConnectError,httpx.PoolTimeout) as exc:
                # No request body was dispatched. Never retry a read/write failure.
                if retry<7:
                    time.sleep(min(50,1.65**retry+random.random()))
                    continue
                error=type(exc).__name__
                break
            except lt.LunaError as exc:
                code=exc.status_code
                if code==429 and retry<7:
                    time.sleep(min(50,1.65**retry+random.random()))
                    continue
                if code in (400,401,403,404,429):
                    with self.lock:
                        append(self.stream,dict(base,status='retryable',code=code))
                    raise RuntimeError(f'Judge rejected request HTTP {code}') from None
                error=f'http_{code}'
                break
            except Exception as exc:
                error=type(exc).__name__
                break
        v=parse(kind,msg) if msg else None
        receipt=dict(base,at=time.time(),response_id=msg.id if msg else None,usage=dict(msg.usage) if msg else None)
        with self.lock:
            self.active.remove(ck)
            self.recent.append(v is None)
            if v is None:
                append(self.stream,dict(receipt,status='unresolved',error=error or 'missing_verdict'))
                self.totals['unresolved']+=1
                if sum(self.recent)>=12:raise RuntimeError('Check unresolved requests before continuing')
                raise Unresolved(kind)
            assert msg.model.startswith(M)
            self.values[ck]=(kind,ident,v,'online')
            append(self.stream,dict(receipt,status='ok',verdict=v,model=msg.model))
            self.pending.remove(ck)
            self.totals[kind]+=1
        return approved(kind,v),'online'


def evaluate(judge,row):
    trail=[]
    if not valid_row(row):return 'invalid',trail
    for role in ('answer','ground','reason'):
        try:accept,origin=judge.check(role,row)
        except Unresolved as exc:return 'unresolved_'+str(exc),trail
        trail.append([role,origin,accept])
        if not accept:return 'reject_'+role,trail
    return 'accepted',trail


def run(workers,paid,finish):
    validate()
    lock=(L/'online.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    if (L/'stop-repeats.json').exists():
        raise RuntimeError('Frozen snapshot. Run local_ct.first_qa.qualified offline.')
    if paid:
        assert os.environ['CT_API_STAGE']=='sft_filters'
        provider.require_key()
    report=read(L/'recovered.json')
    assert report['recovered']['answer']>0 and report['recovered']['ground']>0
    cfg=dict(model=M,version=VERSION,rules=digest([SYSTEM,TOOLS]),bank=sha(st.Q),source=sha(st.BASE),
             extras=read(A/'verified.json')['answers_sha256'],recovery=sha(L/'recovered.json'),target=st.TARGET,
             seed=20261025,effort='none',max_tokens=1024,policy="first-pass-v1")
    if paid:save(L/'policy.json',cfg,True)
    else:
        if (L/'policy.json').exists():assert read(L/'policy.json')==cfg
    order,get=index()
    judge=Judge(paid)
    if paid and workers>48:
        from .transport import Flow
        judge.send=Flow(workers).create
    eligible=list(order)
    selected={}
    outcomes=Counter()
    attempts=Counter()
    vetoes=set()
    blocked=set()
    started=time.monotonic()
    all_decisions=[]
    target=st.TARGET
    assert 1<=workers<=384
    def progress(i):
        obj=dict(time=time.strftime('%F %T'),sample=i+1,selected=len(selected),target=target,
                 decisions=len(all_decisions),outcomes=dict(outcomes),online=dict(judge.totals),
                 unresolved=len(blocked),picked_by_sample=dict(Counter(r['sample_idx']+1 for r in selected.values())))
        if paid:save(L/'progress.json',obj)
        print(json.dumps(obj),flush=True)
    with ThreadPoolExecutor(workers) as pool:
        for i in range(16):
            if len(selected)>=target or not eligible:break
            batch=iter(eligible)
            waiting={}
            done_sub=set()
            next_set=set()
            tick=time.monotonic()
            while True:
                while len(waiting)<min(workers,target-len(selected)):
                    q=next(batch,None)
                    if q is None:break
                    assert attempts[q]==i and q not in blocked|vetoes and q not in selected
                    row=get(q,i)
                    waiting[pool.submit(evaluate,judge,row)]=(q,row)
                if not waiting:break
                completed,_=wait(waiting,timeout=4,return_when=FIRST_COMPLETED)
                for future in completed:
                    q,row=waiting.pop(future)
                    result,trail=future.result()
                    assert q not in done_sub
                    done_sub.add(q); attempts[q]+=1; outcomes[result]+=1
                    all_decisions.append(dict(question_id=q,sample_idx=i,trial_id=row['trial_id'],result=result,trail=trail))
                    if result=='accepted':selected[q]=row
                    elif result=='reject_ground':vetoes.add(q)
                    elif result.startswith('unresolved'):blocked.add(q)
                    else:next_set.add(q)
                if time.monotonic()-tick>12:
                    progress(i);tick=time.monotonic()
            progress(i)
            if paid:
                st.write_rows(L/f'choice-{i:02d}.jsonl',sorted((r for r in all_decisions if r['sample_idx']==i),key=lambda r:r['question_id']))
            eligible=[q for q in eligible if q in next_set]
    choices=[selected[q] for q in sorted(selected)]
    print("Verified accepted first choices",len(choices),"pending",len(blocked),"elapsed",round(time.monotonic()-started))
    if paid:
        assert not judge.active
        judge.stream.close()
        if len(choices)!=target:
            save(L/'incomplete.json',dict(questions=len(choices),missing=target-len(choices),unresolved=len(blocked)))
            print('Original candidate pool exhausted. Verifying partial selection offline.',flush=True)
            return
        st.write_rows(L/'accepted.jsonl',choices)
    if finish:
        assert not paid and len(choices)==target and list(rows(L/'accepted.jsonl'))==choices
        finalize(choices,[st.W])
        final=read(st.T/'complete.json')
        assert final['total']==5104
        save(L/'verified.json',dict(n_selected=target,accepted=sha(L/'accepted.jsonl'),mix=final['mix_sha256'],
             judgments=sha(L/'online.jsonl'),first_accepted=True),True)
        print("Final SFT dataset verified",final['total'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=48)
    g=p.add_mutually_exclusive_group()
    g.add_argument('--allow-paid',action='store_true')
    g.add_argument('--finish',action='store_true')
    opt=p.parse_args()
    run(opt.workers,opt.allow_paid,opt.finish)

