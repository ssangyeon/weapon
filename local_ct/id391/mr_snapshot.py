"""Offline cross-section of the two stages for one shared training seed."""
import json
from .mr_report import MR,MODEL,REF_HASH,sqlite3,identity,build_items,checkitems,records,now
from .mr_stats import tables,compare,derive

def snapshot():
    items=build_items()
    checkitems(items)
    db=sqlite3.connect((MR/'verdicts.sqlite3').resolve().as_uri()+'?mode=ro',uri=True,timeout=30)
    db.execute('begin')
    cache={h:json.loads(v) for h,v in db.execute('select sig,result from verdicts')}
    pending={h for h, in db.execute('select sig from pending')}
    db.close()
    scores,coverage,policies=[],[],{}
    for i in (0,1,2,3):
        j,m,s,_,_,d=identity(i)
        assert s=='10042'
        rows={}
        for r,h,_,_ in records(i,items):
            sc=r['score']
            key=sc['task'],sc['item_id'],sc['order']
            assert key not in rows
            valid=not(sc['invalid'] or sc['clipped'])
            label=derive(cache[h]['result']) if h in cache else None
            status='invalid' if not valid else 'no_trace' if not h else 'waiting' if h not in cache else 'judged' if label is not None else 'schema_error'
            rows[key]=r['subset'],bool(sc['high']) if valid else None,status,label
        assert len(rows)==782
        policies[j,m,s]=rows
        a,b=tables(dict(stage=j,initial=m,seed=s),rows)
        scores+=a
        coverage+=b
    return dict(updated=now(),model=MODEL,judge_sha256=REF_HASH,total_replies=len(cache),
         unconfirmed=len(pending),partial=True,scores=scores,coverage=coverage,paired=compare(policies))
if __name__=='__main__':
    print(json.dumps(snapshot(),separators=(',',':'),allow_nan=False))
