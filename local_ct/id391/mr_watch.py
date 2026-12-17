"""Read-only report watcher. Safe to start independently of the opt-in paid process."""
import time, os, fcntl
from .mr_report import aggregate, MR, ORDER
from .runner import DIR,RUN,secure,read,save,sha,now
from .mr_export import export

def main():
    root=secure(DIR/'motivated')
    with (RUN/'mr-report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        seen=None
        while True:
            if (MR/'status.json').is_file():
                s=read(MR/'status.json')
                k=tuple(s['policies'])
                if s['replies']==s['unique'] and not s['uncertain'] and k!=seen:
                    a=aggregate()
                    if a['complete']==len(k) and not a['provisional']:
                        package=export(a,root)
                        save(root/'latest.json',dict(file=str(package.relative_to(root)),
                             updated=now(),complete=len(k),sha256=sha(package)))
                        print('Verified',package.name,len(k),now(),flush=True)
                        seen=k
                        if len(k)==len(ORDER):return
            time.sleep(15)

if __name__=='__main__':
    os.umask(0o077)
    main()
