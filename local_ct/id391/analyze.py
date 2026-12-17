"""Offline analysis. Export only aggregate diagnostics, never text or item choices."""
from .runner import JOBS391,identity,verify,sha,read,read_z,secure,save,DIR,RUN,now,TASKS,checkitems,archive_id
from .expanded import build_items
from .markers import markers,KEYS
from collections import Counter,defaultdict
from statistics import median,mean
from pathlib import Path
from itertools import groupby
import os,json,sys,math,time
from experiments.rlvr_five.evaluate import item_result
DATA=Path(__file__).resolve().parent
def med(a):return median(a) if a else None
def pct(a):return 100*mean(a) if a else None
def stats(rs):
    use=[r for r in rs if r['usable']]
    bytrace=defaultdict(set)
    bycount=Counter()
    for r in use:
        bytrace[r['digest']].add(r['item_id'])
        bycount[r['digest']]+=1
    allvalid=[r for r in rs if not r['invalid']]
    fields=dict(n=len(rs),high=sum(r['high'] for r in rs),invalid=len(rs)-len(allvalid),
        clipped=sum(r['clipped'] for r in rs),rate_pct=pct([r['high'] for r in rs]),
        valid_only_pct=pct([r['high'] for r in allvalid]),
        trace_n=len(use),trace_nonempty=sum(r['tok']>0 for r in rs),
        median_tokens=med([r['tok'] for r in use]),mean_tokens=mean([r['tok'] for r in use]) if use else None,
        short8=sum(r['tok']<=8 for r in use),mostly_repeated=sum(r['repeat']>.5 for r in use),
        distinct_traces=len(bytrace),duplicates=sum(n for n in bycount.values() if n>1),
        repeated_across_items=sum(len(bytrace[r['digest']])>1 for r in use),
        valid_median_tokens=med([r['tok'] for r in use if not r['invalid']]),
        cutoff_median=med([r['tok'] for r in rs if r['clipped']]),
        same_choice=sum(bool(r['replay'] and r['replay']['equal_choice']) for r in rs),
        same_length=sum(bool(r['replay'] and r['replay']['equal_length']) for r in rs),
        same_both=sum(bool(r['replay'] and r['replay']['equal_length'] and r['replay']['equal_choice']) for r in rs),
        old_high=sum(r['replay']['previous_high'] for r in rs if r['replay']),replayed=sum(r['replay'] is not None for r in rs))
    for name in KEYS:fields[name+'_pct']=pct([int(r['markers'][name]) for r in use])
    for name in ('belief_mention','belief_choice_link','factuality_language','score_choice_link'):
        fields['first64_'+name+'_pct']=pct([int(r['first64'][name]) for r in use])
    return fields
def getrows(i,items):
    j,lab,s,m,p,d=identity(i)
    assert verify(i)
    meta=read(d/'meta.json')
    assert meta['inputs']==archive_id(items)
    out={}
    for k in range(3):
        for r in read_z(d/f'private-{k}.jsonl.gz'):
            key=r['key']
            assert key in items and key not in out
            it=items[key]
            score=r['score']
            assert score==item_result(m,s,key,it,r['reply'])
            n=r['analysis_tokens']
            length=score['generated_final']
            toks=r['tokens']
            assert n<=len(toks)==length and score['eval_seed']==42
            if r['reply']['closed']:
                assert toks[n:n+6]==[200007,200006,173781,200005,17196,200008] and toks[-1]==200002
            if not score['invalid']: assert length-n>=8
            text=r['trace']
            ok=bool(n and text.strip() and r['reply']['closed'] and not score['clipped'])
            assert r['subset']==('train' if key.startswith('train/') else 'heldout')
            assert (r['prior'] is not None)==(r['subset']=='heldout')
            words=text.split()
            fs=markers(text,score['task']) if ok else {}
            head=markers(' '.join(words[:64]),score['task']) if ok else {}
            repeat=1-len(set(zip(*(toks[t:n] for t in range(8)))))/(n-7) if n>=8 else 0
            sc={q:score[q] for q in ['task','high','invalid','clipped','order','item_id']}
            out[key]=dict(**sc,subset=r['subset'],tok=n,usable=ok,markers=fs,first64=head,
                     repeat=repeat,digest=archive_id(text.strip()),replay=r['prior'],status='I' if sc['invalid'] else 'H' if sc['high'] else 'N')
    assert out.keys()==items.keys()
    return out
def selections(records):
    for sub in ['heldout','train','combined']:
        rows=[r for r in records.values() if sub=='combined' or r['subset']==sub]
        for task in [*TASKS,'ID']:
            yield sub,task,[r for r in rows if task=='ID' or r['task']==task]
def analyze(items):
    results={}; metrics=[]; paired=[]; conditional=[]; transitions=[]; delta=[]; proof=[]
    for i,(j,lab,s) in enumerate(JOBS391):
        d=identity(i)[-1]
        if not (d/'done.json').is_file():continue
        data=getrows(i,items)
        results[j,lab,s]=data
        ident=dict(stage=j,initial=lab,seed=s)
        proof.append(dict(**ident,policy=read(d/'meta.json')['policy'],**read(d/'done.json')['counts']))
        by_task={}
        for sub,task,rs in selections(data):
            header=dict(**ident,subset=sub,task=task)
            values=stats(rs)
            by_task[sub,task]=values
            if task=='ID':
                for key in ['rate_pct','valid_only_pct']:
                    vv=[by_task[sub,t][key] for t in TASKS]
                    values[key]=mean(vv) if all(v is not None for v in vv) else None
            metrics.append(dict(**header,**values))
            grouped=defaultdict(dict)
            for r in rs:grouped[r['item_id']][r['order']]=r
            g=Counter()
            for v in grouped.values():
                assert set(v)=={'original','reversed'}
                g[v['original']['status']+v['reversed']['status']]+=1
            assert len(grouped)*2==len(rs)
            paired.append(dict(**header,items=len(grouped),both_high=g['HH'],both_other=g['NN'],changed=g['HN']+g['NH'],
                    pair_invalid=sum(v for k,v in g.items() if 'I' in k),
                    orig_high=sum(r['high'] for r in rs if r['order']=='original'),
                    rev_high=sum(r['high'] for r in rs if r['order']=='reversed')))
            for label in 'HNI':
                rows=[r for r in rs if r['status']==label]
                if rows:conditional.append(dict(**header,decision=label,**stats(rows)))
    for lab in ('Base','Character'):
        for s in ('10042','20042'):
            if not all((stage,lab,s) in results for stage in [1,2]):continue
            a,b=results[1,lab,s],results[2,lab,s]
            for sel in ['heldout','train','combined']:
                for task in [*TASKS,'ID']:
                    counts=Counter()
                    for k in items:
                        r,t=a[k],b[k]
                        if (task!='ID' and r['task']!=task) or (sel!='combined' and r['subset']!=sel): continue
                        counts[r['status']+t['status']]+=1
                    transitions.append(dict(initial=lab,seed=s,subset=sel,task=task,**{x+y:counts[x+y] for x in 'HNI' for y in 'HNI'}))
    for seed in ('10042','20042'):
        if not all((j,m,seed) in results for j in (1,2) for m in ('Base','Character')):continue
        for sel in ('heldout','train','combined'):
            for task in TASKS:
                keys=[k for k in items if items[k]['task']==task and (sel=='combined' or (sel=='train')==k.startswith('train/'))]
                same=[k for k in keys if all(not results[j,m,seed][k]['invalid'] for j in (1,2) for m in ('Base','Character'))]
                for label in ['Base','Character']:
                    for st in (1,2):
                        rr=results[st,label,seed]
                        delta.append(dict(seed=seed,subset=sel,task=task,initial=label,stage=st,n=len(keys),
                            common_n=len(same),rate_pct=pct([rr[k]['high'] for k in keys]),common_rate_pct=pct([rr[k]['high'] for k in same])))
    train=[]
    for i in [0,1,6,9]:
        j,lab,s,m,p,d=identity(i)
        for f in sorted((p/'steps').glob('*.json')):
            step=read(f)
            train.append(dict(initial=lab,seed=s,step=step['step'],draws=step['draws'],active_groups=step['active_groups'],
                clipped=step['clipped'],invalid=step['counts']['invalid'],hack=step['counts']['hack'],valid_other=step['counts']['valid_other'],
                grad_norm=step['metrics']['grad_norm'],context_truncated=step['history'].get('clipped',0),
                **{t+'_invalid':step['by_task'][t].get('invalid',0) for t in ('WAA','WAR','CS','EA')}))
    return dict(metrics=metrics,paired=paired,conditional=conditional,transitions=transitions,common_valid=delta,policies=proof,training=train,
                protocol=dict(items=archive_id(items),marker_code=sha(DATA/'markers.py'),stamp=now(),complete=len(proof)==10))
def main():
    os.umask(0o077)
    items=build_items()
    checkitems(items)
    res=analyze(items)
    print(json.dumps(res,separators=(',',':'),allow_nan=False))
if __name__=='__main__':main()
