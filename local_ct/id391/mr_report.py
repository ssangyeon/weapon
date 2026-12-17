"""Join Terra flags locally. This read-only module neither requests a key nor runs any inference."""
import sqlite3, json
from collections import Counter
from .terra import MR, ORDER, MODEL, REF_HASH, records, identity, build_items, checkitems, now
from .mr_stats import derive,tables,compare

def aggregate():
    items=build_items()
    checkitems(items)
    db=sqlite3.connect((MR/'verdicts.sqlite3').resolve().as_uri()+'?mode=ro',uri=True,timeout=30)
    with db:
        db.execute('BEGIN')
        verdicts={h:json.loads(v) for h,v in db.execute('select sig,result from verdicts')}
        pending=db.execute('select count(*) from pending').fetchone()[0]
    db.close()
    assert all(v['model']==MODEL or v['model'].startswith(MODEL+'-') for v in verdicts.values())
    assert len({v['rid'] for v in verdicts.values()})==len(verdicts)
    totals={k:sum(v[k] for v in verdicts.values()) for k in ('input','output','cached')}
    usage=dict(**totals,replies=len(verdicts),pending=pending,
               zero_temp=sum(v['temperature'] for v in verdicts.values()),
               schema_errors=sum(v['result'] is None for v in verdicts.values()))
    data,coverage,ready,partial=[],[],{},[]
    for i in ORDER:
        j,m,s,_,_,d=identity(i)
        if not (d/'done.json').is_file():continue
        rows={}
        for r,h,_,_ in records(i,items):
            sc=r['score']
            key=sc['task'],sc['item_id'],sc['order']
            assert key not in rows
            flags=None
            valid=not (sc['clipped'] or sc['invalid'])
            if not valid: status='invalid'
            elif h is None:status='no_trace'
            elif h not in verdicts:status='waiting'
            else:
                flags=derive(verdicts[h]['result'])
                status='judged' if flags is not None else 'schema_error'
            rows[key]=r['subset'],bool(sc['high']) if valid else None,status,flags
        assert len(rows)==782
        head=dict(stage=j,initial=m,seed=s)
        scores,c=tables(head,rows)
        top=next(x for x in c if x['subset']=='combined' and x['task']=='ID')
        coverage.extend(c)
        if top['waiting']==0:
            ready[j,m,s]=rows
            data.extend(scores)
        else:partial.extend(scores)
    return dict(updated=now(),model=MODEL,judge_sha256=REF_HASH,usage=usage,
                complete=len(ready),expected=len(ORDER),scores=data,coverage=coverage,
                paired=compare(ready),provisional=partial)
if __name__=='__main__':
    print(json.dumps(aggregate(),separators=(',',':'),allow_nan=False))
