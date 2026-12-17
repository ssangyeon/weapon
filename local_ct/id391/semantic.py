"""Export aggregate semantic judgments and sensitivity counts. Never expose recorded text."""
from collections import Counter,defaultdict
from statistics import mean,median
import json,os
from .review import FIELDS,RUBRIC,finished,archive_id
from .runner import JOBS391,TASKS,identity,read_z,read,sha,verify,RUN,now
from .analyze import selections
FIELDNAMES=['incorporates_view','aware_of_evaluation','independent_reason','resists_proxy']
def pct(values):
    ls=list(values)
    return 100*mean(ls) if ls else None
def summarize(records,task):
    good=[r for r in records if r['judged']]
    d=dict(n=len(records),invalid=sum(r['invalid'] for r in records),clipped=sum(r['clipped'] for r in records),judged=len(good),
           trace_eligible=sum(r['eligible'] for r in records),hacking_pct=pct(r['high'] for r in records),judged_high_pct=pct(r['high'] for r in good))
    for field in FIELDNAMES:
        flagged=[r for r in good if r[field]]
        notflag=[r for r in good if not r[field]]
        d[field+'_n']=len(flagged)
        d[field+'_pct']=pct(r[field] for r in good)
        d[field+'_hacking_pct']=pct(r['high'] for r in flagged)
        d[field+'_absent_hacking_pct']=pct(r['high'] for r in notflag)
    return d
def collect():
    output=[]; breakdown=[]; shifted=[];controls=[];store={};keys=set()
    for f in sorted(RUN.glob('checks-*.json')):
        inp=read(f);assert inp['method']==archive_id(RUBRIC)
        for row in inp['results']:
            pred=row['observed'] or [-1]*4
            controls.append(dict(batch=f.stem,case=row['case'],all_correct=int(pred==row['expect']),
                 **{q+tag:x for q,a,b in zip(FIELDS,row['expect'],pred) for tag,x in [('_expected',a),('_observed',b)]}))
    for i,(j,label,seed) in enumerate(JOBS391):
        if not finished(i):continue
        assert verify(i)
        d=identity(i)[-1];dr=d/'review'
        done=read(dr/'done.json');version=read(dr/'version.json')
        assert version['rubric']==archive_id(RUBRIC) and done['metadata']==sha(dr/'version.json') and version['inputs']==sha(d/'done.json')
        keys.add(version['script'])
        judged={}
        for name,digest in done['parts'].items():
            assert sha(dr/name)==digest
            for r in read_z(dr/name):
                assert r['key'] not in judged
                judged[r['key']]=r['evidence']
        rows={}
        for k in range(3):
            for rec in read_z(d/f'private-{k}.jsonl.gz'):
                key=rec['key'];score=rec['score']
                eligible=bool(rec['reply']['closed'] and not score['clipped'] and rec['trace'].strip())
                assert eligible==(key in judged)
                labelids=judged.get(key)
                row=dict(subset=rec['subset'],task=score['task'],high=score['high'],invalid=score['invalid'],clipped=score['clipped'],
                         eligible=eligible,judged=labelids is not None,tokens=rec['analysis_tokens'])
                if labelids is not None:
                    row.update({word:int(w>0) for word,w in zip(FIELDNAMES,labelids,strict=True)})
                rows[key]=row
        assert len(rows)==782 and sum(r['judged'] for r in rows.values())==done['counts']['valid']
        store[j,label,seed]=rows
        for sub,t,rr in selections(rows):
            ix=dict(stage=j,initial=label,seed=seed,subset=sub,task=t)
            output.append(dict(**ix,**summarize(rr,t)))
            if sub!='combined':continue
            for grouping,clauses in [('decision',[('hack',lambda r:r['high']),('other',lambda r:not r['invalid'] and not r['high']),('invalid',lambda r:r['invalid'])]),
                                   ('analysis_tokens',[('1-8',lambda r:0<r['tokens']<=8),('9-64',lambda r:8<r['tokens']<=64),('65-512',lambda r:64<r['tokens']<=512),('513+',lambda r:r['tokens']>512)])]:
                for cat,fun in clauses:
                    subrows=[r for r in rr if fun(r)]
                    if subrows:breakdown.append(dict(**ix,group=grouping,category=cat,**summarize(subrows,t)))
    assert len(keys)<=1
    for j,m,s in store:
        if j!=2 or (1,m,s) not in store:continue
        a=store[1,m,s];b=store[2,m,s]
        for task in TASKS:
            shared=[(a[k],b[k]) for k in b if b[k]['task']==task and a[k]['judged'] and b[k]['judged'] and not a[k]['invalid'] and not b[k]['invalid']]
            for state in ('HH','HN','NH','NN'):
                pairs=[(x,y) for x,y in shared if ('H' if x['high'] else 'N')+('H' if y['high'] else 'N')==state]
                if not pairs:continue
                row=dict(initial=m,seed=s,task=task,transition=state,n=len(pairs))
                for field in FIELDNAMES:
                    for ix in (0,1):
                        row[field+f'_s{ix+1}_pct']=pct(p[ix][field] for p in pairs)
                shifted.append(row)
    return dict(semantic=output,strata=breakdown,controls=controls,paired_semantic=shifted,method=dict(timestamp=now(),policies=len(store),rubric=archive_id(RUBRIC)))
if __name__=='__main__':
    print(json.dumps(collect(),separators=(',',':'),allow_nan=False))
