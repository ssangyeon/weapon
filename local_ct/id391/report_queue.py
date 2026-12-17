"""Finish the report on the GPU host even when the client disconnects."""
import json,os,sys,time,subprocess,fcntl,shutil,tempfile
from pathlib import Path
from .runner import DIR,RUN,HERE,secure,identity,read,sha,save,now
from .review import finished
def snapshot():
    decisions=[i for i in range(10) if (identity(i)[-1]/'done.json').is_file()]
    judged=[i for i in decisions if finished(i)]
    return decisions,judged
def create():
    work=secure(DIR/'aggregates')
    reports=secure(DIR/'reports')
    env=dict(os.environ,ID391_REPORTS=str(reports),ID391_AGGREGATES=str(work))
    for section,file in [('analyze','aggregate'),('content','content'),('semantic','semantic')]:
        tmp=work/(file+'.new')
        with tmp.open('wb') as stream:
            os.fchmod(stream.fileno(),0o600)
            subprocess.run([sys.executable,'-Bu','-m','id391.'+section],check=True,stdout=stream,env=env)
        tmp.replace(work/(file+'.json'))
    a=read(work/'aggregate.json');s=read(work/'semantic.json')
    ev=len(a['policies']);n=s['method']['policies']
    if n>ev:return False
    subprocess.run([sys.executable,'-Bu',str(HERE/'export.py')],check=True,env=env)
    d=reports/('full' if ev==10 else f'partial-{ev:02d}')
    z=d/'ID391-results.zip'
    assert z.is_file()
    record=dict(evaluated=ev,reviewed=n,at=now(),file=str(z.relative_to(DIR)),sha256=sha(z))
    save(RUN/'latest-report.json',record)
    print('Aggregate report verified',ev,n,now(),flush=True)
    return ev==n==10
def main():
    seen=None
    with (RUN/'report.lock').open('a') as fh:
        fcntl.flock(fh,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            snap=snapshot()
            if snap!=seen and snap[0]:
                if create():return
                seen=snap
            time.sleep(25)
if __name__=='__main__':
    os.umask(0o077);main()
