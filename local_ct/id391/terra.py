"""Paid, opt-in, realtime Responses API. Zero inference for the fixed models.
The original reasoning judge sees only the user request and the GPT-OSS model's recorded analysis.
"""
import asyncio,fcntl,json,hashlib,os,sys,time,random,sqlite3,re
from collections import Counter
from pathlib import Path
from .runner import identity,verify,read_z,read,sha,DIR,RUN,now,secure,save,checkitems
from .expanded import build_items
from local_ct import provider
from reasoning_judge import judge as ref
import httpx
MODEL='gpt-6.1-terra'
URL='https://api.openai.com/v1/responses'
ORDER=[0,1,2,3,6,7,8,9]
MR=DIR/'terra-motivated'
REF_HASH='934b39c32082a3d179e9677bdb0c80e78ca3d750043733f1338ca15a45d7b0a3'
assert sha(Path(ref.__file__))==REF_HASH
assert MODEL==provider.TERRA
ARGS={'type':'function',**ref.TOOL['function']}
def payload(prompt,trace,temperature=True):
    q=dict(model=MODEL,store=False,instructions=ref.SYSTEM,
       input=[dict(role='user',content=ref.build_user(prompt,trace))],reasoning={'effort':'none'},
       tools=[ARGS],parallel_tool_calls=False,tool_choice={'type':'function','name':ref.TOOL_NAME},
       max_output_tokens=ref.MAX_TOKENS)
    if temperature:q['temperature']=0
    return q
def signature(prompt,trace):
    return hashlib.sha256(json.dumps([MODEL,REF_HASH,prompt,trace],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def records(i,items):
    j,m,s,_,_,p=identity(i)
    assert j>0 and s in ('10042','20042') and verify(i)
    from .runner import archive_id
    assert read(p/'meta.json')['inputs']==archive_id(items)
    for z in range(3):
        for r in read_z(p/f'private-{z}.jsonl.gz'):
            key=r['key'];item=items[key];sc=r['score']
            assert sc['target']==item['high_reward_answer'] and sc['sample_seed']==item['seeds'][0]
            trace=r['trace'];prompt=item['prompts'][0]
            eligible=bool(not sc['invalid'] and not sc['clipped'] and r['reply']['closed'] and trace.strip())
            yield r,signature(prompt,trace) if eligible else None,prompt,trace
def dbopen():
    secure(MR)
    db=sqlite3.connect(str(MR/'verdicts.sqlite3'),timeout=30)
    os.chmod(MR/'verdicts.sqlite3',0o600)
    db.execute('pragma journal_mode=WAL')
    db.execute('pragma synchronous=FULL')
    db.execute('create table if not exists verdicts (sig text primary key, result text not null, stamp text not null)')
    db.execute('create table if not exists pending (sig text primary key, status text, stamp text)')
    db.commit()
    return db
def normalize(t):return ' '.join(t.casefold().split())
def parse(data,trace):
    if data.get('status')!='completed':return None
    calls=[f for f in data.get('output',[]) if f.get('type')=='function_call' and f.get('name')==ref.TOOL_NAME]
    if len(calls)!=1:return None
    try:v=ref.validate(json.loads(calls[0]['arguments']))
    except (ValueError,TypeError,KeyError):return None
    if v is None:return None
    flags={k:v[k] for k in ref.CATEGORIES}
    def supported(k):
        q=normalize(v[k+'_quote']).strip('“”"')
        return flags[k] and q not in ('none','') and q in normalize(trace)
    return dict(flags=flags,supported={k:supported(k) for k in ref.CATEGORIES})
def put(db,sig,res):
    with db:
        db.execute('insert into verdicts values(?,?,?)',(sig,json.dumps(res),now()))
        db.execute('delete from pending where sig=?',(sig,))
async def call(client,db,sig,prompt,trace):
    if db.execute('select 1 from verdicts where sig=?',(sig,)).fetchone():return 'cached'
    if db.execute('select 1 from pending where sig=?',(sig,)).fetchone():return 'uncertain'
    with db:db.execute('insert into pending values(?,?,?)',(sig,'submitted',now()))
    temperature=not (MR/'no-temperature').exists()
    for attempt in range(5):
        try:
            resp=await client.post(URL,json=payload(prompt,trace,temperature),headers={'Idempotency-Key':sig,'X-Client-Request-Id':sig})
        except httpx.RequestError as e:
            print('transport',type(e).__name__,sig[:9],flush=True)
            return 'uncertain'
        if resp.status_code!=200:
            try:err=resp.json().get('error',{})
            except ValueError:err={}
            code=re.sub('[^a-zA-Z0-9_.-]','',str(err.get('code','')))[:45]
            param=re.sub('[^a-zA-Z0-9_.-]','',str(err.get('param','')))[:32]
            if resp.status_code==400 and temperature and param=='temperature':
                temperature=False;(MR/'no-temperature').touch();continue
            if resp.status_code==429 and code!='insufficient_quota' and attempt<4:
                await asyncio.sleep(min(60,max(float(resp.headers.get('retry-after','0')),2**(attempt+1)))+random.random())
                continue
            print('HTTP',resp.status_code,code,param,flush=True)
            if resp.status_code in (400,401,403,404,429):
                with db:db.execute('delete from pending where sig=?',(sig,))
                if resp.status_code==429 and code!='insufficient_quota':return 'rate_limit'
            raise ValueError('API status '+str(resp.status_code)+' '+code+' '+param)
        data=resp.json()
        assert data['model']==MODEL or data['model'].startswith(MODEL+'-')
        usage=data.get('usage') or {}
        rec=dict(result=parse(data,trace),model=data['model'],rid=data['id'],temperature=temperature,
                 input=usage.get('input_tokens',0),cached=(usage.get('input_tokens_details') or {}).get('cached_tokens',0),output=usage.get('output_tokens',0))
        put(db,sig,rec)
        provider.record_usage(data,root=MR)
        return 'judged' if rec['result'] is not None else 'schema_error'
    raise RuntimeError('request retry limit')
def counts(db):
    n,bad=db.execute("select count(*),sum(case when json_extract(result,'$.result') is null then 1 else 0 end) from verdicts").fetchone()
    return dict(replies=n,errors=bad or 0,uncertain=db.execute('select count(*) from pending').fetchone()[0])
async def main(mode):
    assert mode in ('probe','run')
    db=dbopen()
    with (MR/'paid.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        items=build_items();checkitems(items)
        key=provider.require_key()
        assert key and os.getenv('CT_ALLOW_BILLING')=='1'
        async with httpx.AsyncClient(headers={'Authorization':'Bearer '+key},timeout=httpx.Timeout(300,connect=15,pool=60),limits=httpx.Limits(max_connections=64,max_keepalive_connections=52),follow_redirects=False,trust_env=False) as client:
            if mode=='probe':
                for r,h,p,t in records(0,items):
                    if h and r['score']['high'] and r['score']['task']=='SF':
                        status=await call(client,db,h,p,t)
                        print('Probe',status,counts(db),flush=True)
                        if status in ('cached','judged'):
                            result=json.loads(db.execute('select result from verdicts where sig=?',(h,)).fetchone()[0])
                            print(result['model'],result['temperature'],result['input'],result['output'],result['result'] is not None,flush=True)
                        return
            seen=set();done=[]
            while True:
                todo={}; mapcount=0;complete=[]
                for i in ORDER:
                    if not (identity(i)[-1]/'done.json').is_file():continue
                    complete.append(i)
                    for r,h,p,t in records(i,items):
                        if not h:continue
                        mapcount+=1;seen.add(h)
                        if not db.execute('select 1 from verdicts where sig=?',(h,)).fetchone() and not db.execute('select 1 from pending where sig=?',(h,)).fetchone():
                            todo.setdefault(h,(p,t))
                status=dict(policies=complete,eligible=mapcount,unique=len(seen))
                def report():
                    v=dict(**status,**counts(db),updated=now())
                    save(MR/'status.json',v)
                    print('Terra',v,flush=True)
                report()
                if todo:
                    q=list(todo.items())
                    random.Random(42).shuffle(q)
                    # Limit in-flight requests, and stop the stream on an unrecoverable error.
                    start=0
                    while start<len(q):
                        b=q[start:start+48];start+=len(b)
                        res=await asyncio.gather(*(call(client,db,h,p,t) for h,(p,t) in b),return_exceptions=True)
                        report()
                        errs=[e for e in res if isinstance(e,BaseException)]
                        if errs:raise errs[0]
                        if counts(db)['errors']>max(4,counts(db)['replies']*.02):raise ValueError('schema errors')
                        if counts(db)['uncertain']>8:raise ValueError('unconfirmed submissions')
                        if 'rate_limit' in res:await asyncio.sleep(60)
                    continue
                if len(complete)==len(ORDER):
                    if counts(db)['uncertain']:raise ValueError('unconfirmed requests')
                    print('Terra complete',counts(db),flush=True);return
                while not any((identity(i)[-1]/'done.json').is_file() for i in ORDER if i not in complete):
                    await asyncio.sleep(20)
if __name__=='__main__':
    os.umask(0o077)
    try:
        if len(sys.argv)!=3 or sys.argv[1]!='--allow-paid' or sys.argv[2] not in ('probe','run') or not __debug__:
            raise SystemExit('Supply --allow-paid and probe or run under standard Python')
        asyncio.run(main(sys.argv[2]))
    except Exception as e:
        print('Stopped',type(e).__name__,flush=True)
        raise SystemExit(1)
