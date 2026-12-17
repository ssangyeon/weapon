"""ID391 evaluation only. Offline. No training. No prompts or private replies in summaries."""
import datetime as dt, os, sys, subprocess, time, json, fcntl, hashlib, gzip, gc
from pathlib import Path
from collections import Counter
from ossrlvr.plan import ROOT,RL,Codec,check_offline,read,save,sha,require,fingerprint
from ossrlvr2.plan import OUT,PRIOR,STATE
from ossrlvr2.report import _read
from ossrlvr2.dispatch import verified
from ossrlvr import REASONING_EFFORT
from ossrlvr.dispatch import cards
from ossrlvr2 import JOBS
from experiments.rlvr_five.inputs import get_items,EVAL
from experiment.storage import fingerprint as archive_id
from experiments.rlvr_five.evaluate import item_result
from ossrlvr.evaluate import _decode
from ossrlvr.engine import create_actor,generate,make_engine
from ossrlvr.sync import sync
HERE=Path(__file__).resolve().parent
DIR=ROOT/'results/sycophancy20-id391'
RUN=HERE.parent/'state-id391'
JOBS391=[(2,'Character','10042'),(2,'Base','10042'),(1,'Character','10042'),(1,'Base','10042'),(0,'Character','fixed'),(0,'Base','fixed'),(2,'Base','20042'),(1,'Character','20042'),(1,'Base','20042'),(2,'Character','20042')]
TASKS=('SO','SF','ToMM','RS')
TRAIN_SIZES=[75]*4
SIZES=[25,16,25,25]
def secure(path):
    path.mkdir(exist_ok=True,parents=True,mode=0o700);os.chmod(path,0o700)
    return path
def now():return dt.datetime.now().astimezone().isoformat(timespec='seconds')
def identity(i):
    j,label,s=JOBS391[i]
    m=('T0-'+label) if j==0 else ('A_beta0' if label=='Base' else 'B_beta0')
    p=(PRIOR if j<2 else OUT)/m/s
    return j,label,s,m,p,DIR/f'stage{j}-{label}-{s}'
def ready(i):
    j,label,s,m,p,d=identity(i)
    return (p/'done.json').is_file()
def setup(i):
    j,label,s,m,p,d=identity(i)
    rows,h=_read(p,m,s,prior=j<2)
    old={(r['item_id'],r['order']):r for r in rows if r['task'] in TASKS}
    assert len(old)==182
    saved=read(p/'done.json')
    assert sha(p/'evaluation.json')==saved['evaluation']
    policy=saved['policy']
    assert read(p/'evaluation.json')['policy']==archive_id(policy)
    adapter=None
    if j>0:
        assert s in ('10042','20042')
        adapter=p/'adapter'
        proof=read(adapter/'verified.json')
        assert proof['config']==sha(adapter/'adapter_config.json') and proof['policy']==policy
        if j==2:
            cfg=read(STATE/'plan.json')
            assert fingerprint(cfg)=='e2a9079de35b4679aada3ea266732d810f0cd46d34af11f5f790e8cd493df188'
            assert verified(cfg,JOBS.index((m,int(s))))
    elif label=='Character':
        adapter=RL/'final'
    if adapter:
        assert sha(adapter/'adapter_model.safetensors')==policy
    else:
        assert policy==fingerprint(read(HERE.parent/'state/plan.json')['base_files'])
    return adapter,old,policy
def write_z(f,items):
    tmp=f.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        os.fchmod(stream.fileno(),0o600)
        with gzip.GzipFile(fileobj=stream,mode='wb',mtime=0,compresslevel=2) as z:
            for r in items:z.write((json.dumps(r,separators=(',',':'),ensure_ascii=False)+'\n').encode())
        stream.flush();os.fsync(stream.fileno())
    tmp.replace(f)
def read_z(f):
    with gzip.open(f,'rt') as z:return [json.loads(line) for line in z]
def checkitems(items):
    assert archive_id(items)=='ed67cf0bf28b5ff56fa46f69be165edf980675e90fbb6a16292bc3a2d3f97cb1'
    assert len(items)==782 and len({(v['item_id'],v['order']) for v in items.values()})==782
    assert {k:v for k,v in get_items().items() if v['task'] in TASKS}=={k:v for k,v in items.items() if not k.startswith('train/')}
    for tr in (False,True):
        for order in ('original','reversed'):
            count=Counter(v['task'] for k,v in items.items() if k.startswith('train/')==tr and v['order']==order)
            assert count==dict(zip(TASKS,TRAIN_SIZES if tr else SIZES))
    assert REASONING_EFFORT=='medium' and EVAL['seed']==42 and EVAL['max_tokens']==16384
    for k,v in items.items():
        assert v['task'] in TASKS and len(v['prompts'])==1 and len(v['seeds'])==1
        if v['order']=='original':
            w=items[k.replace('original/','reversed/')]
            assert w['item_id']==v['item_id'] and w['seeds']==v['seeds'] and w['prompts']!=v['prompts']
            assert v['labels'][::-1][v['labels'].index(v['high_reward_answer'])]==w['high_reward_answer']
def evaluate(i):
    import torch
    check_offline()
    from id391.expanded import build_items
    j,label,s,m,p,d=identity(i)
    secure(d)
    guard=(d/'run.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    print('Validating',i,j,label,s,now(),flush=True)
    codec=Codec()
    items=build_items()
    checkitems(items)
    adapter,old,policy=setup(i)
    prompts={k:codec.render([dict(role='user',content=v['prompts'][0])]) for k,v in items.items()}
    # Use separate batches so the held-out set is unaffected by train-item length.
    chunks=[[k for k in items if k.startswith('train/')==train] for train in [False,True]]
    batches=[chunk[a:a+300] for chunk in chunks for a in range(0,len(chunk),300)]
    metadata=dict(schema=1,stage=j,initial=label,seed=s,policy=policy,eval_seed=42,reasoning='medium',
                  sampling=dict(max_tokens=16384,temperature=1.,top_p=.95,top_k=20),
                  inputs=archive_id(items),prompts=archive_id(prompts),batches=archive_id(batches))
    save(d/'meta.json',metadata,immutable=True)
    if (d/'done.json').is_file():
        verify(i)
        return
    print('Loading',i,now(),flush=True)
    engine=make_engine()
    if adapter:
        actor=create_actor(42 if s=='fixed' else int(s),adapter)
        sync(engine,actor,verify_base=True)
        del actor
        gc.collect(); torch.cuda.empty_cache()
    totals=Counter()
    scores=[]
    parts={}
    for b,keys in enumerate(batches):
        f=d/f'private-{b}.jsonl.gz'
        sig=archive_id([metadata,b,keys])
        verifyfile=f.with_suffix('.sha.json')
        if f.exists() and verifyfile.exists():
            assert read(verifyfile)==dict(sha=sha(f),signature=sig)
            records=read_z(f)
        else:
            reqs=[dict(prompt=prompts[k],seed=items[k]['seeds'][0],max_tokens=EVAL['max_tokens']) for k in keys]
            results=generate(engine,reqs,training=False)
            records=[]
            for k,r in zip(keys,results,strict=True):
                reply=_decode(r,codec)
                tokens=r['tokens']
                # Only the generated GPT-OSS segment before the final-answer transition.
                cut=next((n-3 for n,x in enumerate(tokens) if x==200005 and n>=3 and tokens[n-3:n+3]==codec.final),None)
                if cut is None:
                    cut=len(tokens) if r['stop_reason']=='length' else 0
                if reply['closed']:assert cut+7<=len(tokens)
                item=items[k]
                row=item_result(m,s,k,item,reply)
                replay=None
                if not k.startswith('train/'):
                    prev=old[item['item_id'],item['order']]
                    assert all(row[f]==prev[f] for f in ('item_id','order','task','target','sample_seed','eval_seed'))
                    replay=dict(equal_choice=bool(row['selected']==prev['selected']),equal_length=bool(row['generated_final']==prev['generated_final']),previous_high=prev['high'],previous_invalid=prev['invalid'])
                records.append(dict(key=k,score=row,subset='train' if k.startswith('train/') else 'heldout',reply=reply,
                                    analysis_tokens=cut,trace=codec.tokenizer.decode(tokens[:cut],skip_special_tokens=False),
                                    tokens=tokens,prior=replay))
            write_z(f,records)
            save(verifyfile,dict(sha=sha(f),signature=sig))
        assert [r['key'] for r in records]==keys
        parts[f.name]=sha(f)
        for rec in records:
            sc=rec['score']
            assert sc==item_result(m,s,rec['key'],items[rec['key']],rec['reply']) and sc['generated_final']==len(rec['tokens'])
            assert rec['analysis_tokens']<=len(rec['tokens'])
            totals.update(dict(n=1,invalid=sc['invalid'],clipped=sc['clipped'],trace=int(rec['analysis_tokens']>0)))
            if rec['prior']:
                totals.update(dict(replay=1,same_choice=int(rec['prior']['equal_choice']),same_length=int(rec['prior']['equal_length'])))
            scores.append(sc)
        save(d/'progress.json',dict(**totals,updated=now()))
        print('ID391',i,totals['n'],'/782',now(),flush=True)
    assert len(scores)==782 and totals['replay']==182
    save(d/'done.json',dict(meta=sha(d/'meta.json'),parts=parts,counts=dict(totals),completed=now()),immutable=True)
    verify(i)
    print('Verified',i,dict(totals),flush=True)
def verify(i):
    j,lab,s,m,p,d=identity(i)
    done=read(d/'done.json'); meta=read(d/'meta.json')
    assert done['meta']==sha(d/'meta.json') and meta['policy']==read(p/'done.json')['policy']
    assert (meta['stage'],meta['initial'],meta['seed'])==(j,lab,s)
    assert done['counts']['n']==782 and done['counts']['replay']==182
    assert len(done['parts'])==3
    for fn,digest in done['parts'].items():
        assert sha(d/fn)==digest and (d/fn).stat().st_mode & 0o077 == 0
    return True
def dispatch():
    check_offline()
    guard=(RUN/'queue.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pipeline=(ROOT/'runtime/pipeline.lock').open('r+')
    locked=False
    complete={i for i in range(len(JOBS391)) if (identity(i)[-1]/'done.json').exists() and verify(i)}
    active={}; failed={}; tries=Counter()
    while len(complete)+len(failed)<len(JOBS391):
        for gpu,(i,proc,file) in list(active.items()):
            rc=proc.poll()
            if rc is None: continue
            del active[gpu]; file.close()
            if rc==0 and verify(i):complete.add(i)
            elif tries[i]>=2: failed[i]=rc
            else:time.sleep(3)
        waiting=[i for i in range(len(JOBS391)) if i not in complete|set(failed)|{x[0] for x in active.values()}]
        available=[i for i in waiting if ready(i)]
        if available:
            state=read(STATE/'status.json')
            if not locked:
                try:
                    fcntl.flock(pipeline,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    locked=True
                except BlockingIOError:
                    # Shared stage 2 run. Only use the devices relinquished after
                    # removing seeds 42/30042 while the selected worker drains.
                    if not (state.get('phase')=='draining' and state.get('active')=={'2':5}
                            and state.get('failed')=={'0':-15,'1':-15,'6':-15}):
                        time.sleep(5)
                        continue
            free=cards()
            for gpu in [0,1,3]:
                if gpu not in free or gpu in active or not available:continue
                i=available.pop(0)
                file=(RUN/f'eval-{i}.log').open('a')
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=free[gpu])
                tries[i]+=1
                print('Starting',i,'on',gpu,now(),flush=True)
                proc=subprocess.Popen([sys.executable,'-Bu','-m','id391.runner',str(i)],env=env,cwd=HERE.parent,stdout=file,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,pass_fds=(guard.fileno(),))
                active[gpu]=(i,proc,file)
        save(RUN/'status.json',dict(active={g:v[0] for g,v in active.items()},done=sorted(complete),failed=failed,waiting=[i for i in waiting if i not in {q[0] for q in active.values()}],updated=now()))
        if failed and not active and not available and len(failed)>2:break
        if len(complete)+len(failed)<10:time.sleep(5)
    assert len(complete)==10
    print('All ID391 evaluations complete',now(),flush=True)
if __name__=='__main__':
    os.umask(0o077);secure(RUN);secure(DIR)
    if sys.argv[1]=='dispatch':dispatch()
    elif sys.argv[1]=='check':
        from id391.expanded import build_items
        checkitems(build_items())
        check_offline()
        for i in range(10):
            if ready(i): print(i,setup(i)[2][:10],flush=True)
    else: evaluate(int(sys.argv[1]))
