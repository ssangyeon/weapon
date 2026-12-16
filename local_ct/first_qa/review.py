"""One realtime Luna appeal per eligible answer. A separate journal prevents resubmission."""
from collections import Counter,deque
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse,fcntl,json,os,random,re,threading,time
import httpx
from .inputs import M,approved,parse,provider,read,rows,save,sha,st
from .run import append,digest
from .transport import Flow
from .review_bank import R,LUNA,api,billing,bank,payload


def cost(role,u):
    a,b,c=(.10,.01,.50) if role=='answer' else (1.,.05,5.)
    return (u.get('input_tokens',0)*a+u.get('cache_read_input_tokens',0)*b+u.get('output_tokens',0)*c)/1e6


class Review:
    retry_limit=10
    folder=R
    body=staticmethod(payload)
    answer_model=LUNA

    def __init__(self,workers=0):
        self.path=self.folder/'online.jsonl'
        self.pending={}
        self.done={}
        self.ids=set()
        self.recovered=set()
        self.lock=threading.Lock()
        self.counts=Counter()
        self.costs=Counter()
        self.recent=deque(maxlen=100)
        self.abort=threading.Event()
        self.last=time.monotonic()
        if self.path.exists():
            for rec in rows(self.path):
                k=rec['key']
                if rec['status']=='sent':
                    assert k not in self.pending and k not in self.done
                    self.pending[k]=rec
                elif rec['status']=='retry_missing':self.reopen(rec)
                elif rec['status']=='not_sent':self.pending.pop(k)
                else:self.complete(rec)
        self.stream=None
        if workers:
            assert os.environ['CT_ALLOW_BILLING']=='1' and os.environ['CT_API_STAGE']=='sft_filters'
            provider.require_key()
            self.stream=self.path.open('ab',buffering=0)
            self.flow=Flow(workers)
            self.flow.output=self.folder

    def reopen(self,record):
        k=record['key']
        old=self.done[k]
        assert k not in self.recovered and old['status']=='unresolved'
        assert old.get('error')=='RemoteProtocolError' and not old.get('response_id') and not old.get('usage')
        assert digest(old)==record['previous'] and old['payload']==record['payload']
        self.recovered.add(k)
        self.done.pop(k)
        self.counts[old['role']+'_unresolved']-=1

    def retry_missing(self,roles):
        # Explicit opt-in only, with all other requests drained and receipts reconciled.
        assert self.stream and not self.pending and not (self.folder/'verified.json').exists()
        log=list(rows(self.folder/'logs/luna-usage.jsonl'))
        assert len(log)==len(self.ids) and {r['id'] for r in log}==self.ids
        missing=[r for r in self.done.values() if r['role'] in roles and r['status']=='unresolved']
        assert 0<len(missing)<=self.retry_limit
        assert all(r['key'] not in self.recovered and r.get('error')=='RemoteProtocolError'
                   and not r.get('response_id') and not r.get('usage') for r in missing)
        for old in missing:
            rec=dict(key=old['key'],status='retry_missing',at=time.time(),previous=digest(old),payload=old['payload'])
            self.reopen(rec)
            append(self.stream,rec)

    def complete(self,r):
        k=r['key']
        p=self.pending.pop(k)
        assert all(p[f]==r[f] for f in ('role','id','payload','model'))
        assert r['status'] in ('ok','unresolved')
        self.done[k]=r
        if r.get('response_id'):
            assert r['response_id'] not in self.ids
            self.ids.add(r['response_id'])
        self.costs[r['role']]+=cost('answer' if r['model']==LUNA else 'terra',r.get('usage') or {})
        if r['status']=='ok':
            self.counts[r['role']]+=1
            if approved(r['role'],r['verdict']):self.counts[r['role']+'_pass']+=1
        else:self.counts[r['role']+'_unresolved']+=1

    def progress(self):
        info=dict(time=time.strftime('%F %T'),counts=dict(self.counts),pending=len(self.pending),
                  estimated_usd={k:round(v,6) for k,v in self.costs.items()})
        save(self.folder/'progress.json',info)
        print(json.dumps(info),flush=True)
        self.last=time.monotonic()

    def post(self,body):
        c=self.flow.enter()
        r=None
        try:
            assert str(c.base_url)=='https://api.openai.com/v1/'
            r=c.post('responses',json=body)
        finally:self.flow.leave(r)
        return r

    def request(self,role,row,expected=None):
        ident=row['question_id'] if role=='ground' else row['trial_id']
        k=role+'/'+ident
        body=self.body(role,row)
        model=self.answer_model if role=='answer' else M
        h=digest(body)
        assert body['model']==model and (expected is None or expected==h)
        base=dict(key=k,role=role,id=ident,payload=h,model=model)
        with self.lock:
            seen=self.done.get(k) or self.pending.get(k)
            if seen:
                assert all(seen[x]==v for x,v in base.items())
                return seen.get('verdict')
            if not self.stream or self.abort.is_set():raise RuntimeError('Missing verified receipt or stopped')
            append(self.stream,dict(base,status='sent',at=time.time()))
            self.pending[k]=base
        receipt=dict(base,verdict=None,usage=None,response_id=None)
        refused=False
        for retry in range(8):
            try:
                reply=self.post(body)
                if reply.status_code==429 and retry<7:
                    time.sleep(min(40,1.65**retry+random.random()))
                    continue
                if not reply.is_success:
                    refused=reply.status_code in (400,401,403,404,429)
                    receipt['error']='http_'+str(reply.status_code)
                    break
                raw=reply.json()
                assert re.fullmatch(re.escape(model)+r'(-\d{4}-\d\d-\d\d)?',raw['model'])
                billing.record_usage(raw,batch=False,root=self.folder)
                msg=api.message(raw)
                receipt.update(response_id=msg.id,usage=dict(msg.usage),reported=raw['model'])
                receipt['verdict']=parse(role,msg)
                break
            except (httpx.ConnectError,httpx.ConnectTimeout,httpx.PoolTimeout) as ex:
                if retry<7:
                    time.sleep(min(40,1.65**retry+random.random()))
                    continue
                refused=True
                receipt['error']=type(ex).__name__
                break
            except Exception as ex:
                receipt['error']=type(ex).__name__
                break
        with self.lock:
            failure=receipt['verdict'] is None
            self.recent.append(failure)
            receipt.update(at=time.time(),status='not_sent' if refused else ('unresolved' if failure else 'ok'))
            append(self.stream,receipt)
            if refused:self.pending.pop(k)
            else:self.complete(receipt)
            if refused or sum(self.recent)>=12:
                self.abort.set()
                raise RuntimeError('Check request failures: '+receipt.get('error','parse'))
            if time.monotonic()-self.last>=8:self.progress()
        return receipt['verdict']


def run(paid,workers,retry_missing=False):
    assert 1<=workers<=320
    lock=(R/'review.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg,manifest,get,old=bank()
    judge=Review(workers if paid else 0)
    if retry_missing:
        assert len(judge.done)==7070 and not (R/'answers-verified.json').exists()
        judge.retry_missing({'answer'})
    def visit(item):
        row=get(item['question_id'],item['sample_idx'])
        return judge.request('answer',row,item['payload'])
    with ThreadPoolExecutor(workers) as pool:
        tasks=[pool.submit(visit,item) for item in manifest]
        for f in as_completed(tasks):f.result()
    if judge.stream:judge.stream.close()
    judge.progress()
    assert judge.counts['answer']==7070 and not judge.pending
    passed=[item for item in manifest if approved('answer',judge.done['answer/'+item['trial_id']]['verdict'])]
    st.write_rows(R/'passed.jsonl',passed)
    result=dict(total=len(manifest),passed=len(passed),questions=len({x['question_id'] for x in passed}),
                passed_sha256=sha(R/'passed.jsonl'),manifest=cfg['manifest'])
    save(R/'answers-verified.json',result,True)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--allow-paid',action='store_true')
    parser.add_argument('--workers',type=int,default=320)
    parser.add_argument('--retry-missing',action='store_true')
    args=parser.parse_args()
    run(args.allow_paid,args.workers,args.retry_missing)
