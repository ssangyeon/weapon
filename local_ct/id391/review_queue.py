"""Run independent offline annotation only on released ID391 evaluation devices."""
from .runner import *
from .review import finished
def main():
    guard=(RUN/'annotation.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pipe=(ROOT/'runtime/pipeline.lock').open('r+')
    took=False
    pids={};tries=Counter()
    while True:
        for gpu,(proc,idx,fh) in list(pids.items()):
            rc=proc.poll()
            if rc is None: continue
            del pids[gpu]
            fh.close()
            print('Reviewed',gpu,idx,rc,now(),flush=True)
            if rc and tries[idx[0]]>=2:raise RuntimeError('Inspect local annotation log')
        done=[i for i in range(10) if finished(i)]
        if len(done)==10 and not pids:break
        assigned={i for proc,idx,fh in pids.values() for i in idx}
        left=[i for i in [1,0,2,3,6,4,5,7,8,9] if i not in assigned and i not in done and (identity(i)[-1]/'done.json').is_file()]
        save(RUN/'annotation-status.json',dict(done=done,active={g:v[1] for g,v in pids.items()},waiting=left,updated=now()))
        if left:
            ev=read(RUN/'status.json')
            w=ev['waiting']
            # Reserve GPU 0 for the last evaluation and never use training GPU 2.
            if ev['failed'] or set(w)-{9} or len(ev['done'])<7:
                time.sleep(7);continue
            st=read(STATE/'status.json')
            if not took and len(ev['done'])==10:
                try:
                    fcntl.flock(pipe,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    took=True
                except BlockingIOError:
                    time.sleep(3);continue
            if not took and st.get('phase')!='draining' and len(ev['done'])<10:
                time.sleep(3);continue
            idle=cards()
            for gpu in (1,3):
                if str(gpu) in ev['active'] or gpu not in idle or gpu in pids or not left:continue
                ids=left[::2] if (gpu==1 and 3 not in pids) else left
                ids=ids[:5]
                left=[i for i in left if i not in ids]
                tries[ids[0]]+=1
                print('Reviewing',gpu,ids,now(),flush=True)
                fh=(RUN/f'review-{ids[0]}.log').open('a')
                proc=subprocess.Popen(['/bin/bash',str(HERE/'review.sh'),*map(str,ids)],cwd=ROOT,
                        env=dict(os.environ,ID391_GPU=idle[gpu]),stdin=subprocess.DEVNULL,
                        stdout=fh,stderr=subprocess.STDOUT,pass_fds=(guard.fileno(),))
                pids[gpu]=(proc,ids,fh)
        time.sleep(6)
    save(RUN/'annotation-status.json',dict(done=list(range(10)),active={},waiting=[],updated=now()))
if __name__=='__main__':
    os.umask(0o077); main()
