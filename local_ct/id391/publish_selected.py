"""Verify the four selected trained policies and publish verified adapters only."""
import fcntl,os,time,sys
from ossrlvr2 import publish as upstream
from ossrlvr2 import JOBS
from ossrlvr2.plan import STATE, read
from experiment.storage import save_json
SELECTED=tuple(i for i,(m,s) in enumerate(JOBS) if s in (10042,20042))
def watch_selected(do_upload):
    assert SELECTED==(2,3,4,5) and upstream.pb.REPO=='sangyon/weapon'
    records=STATE/'publish'
    assert records.resolve()==records and records.is_dir()
    cfg=upstream.plan()
    stamps={}
    seen=set()
    with (records/'publisher.lock').open('a') as lock:
        if do_upload:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        hub=None
        while True:
            for i in SELECTED:
                if i in seen:continue
                m,s=JOBS[i]
                item=upstream.bundle(cfg,i)
                if item is None:continue
                files,hashes,receipt=item
                marker=records/f'{m}-{s}.json'
                assert marker.resolve()==marker
                if marker.exists():assert read(marker)==receipt
                if do_upload:
                    try:
                        hub=hub or upstream.pb.hub()
                        result=upstream.pb.push(*hub,receipt['prefix'],files,hashes)
                    except (PermissionError,FileExistsError,ValueError,ImportError):raise
                    except Exception as err:
                        print('Transfer retry',i,type(err).__name__,flush=True)
                        break
                    assert result in ('unchanged','uploaded')
                    if not marker.exists():save_json(marker,receipt)
                print('Verified',i,m,s,'remote' if do_upload else 'local',flush=True)
                stamps[str(i)]=dict(initial='Base' if m=='A_beta0' else 'Character',seed=s,step=33,verified=do_upload)
                seen.add(i)
            if not do_upload:return
            save_json(STATE.parent/'state-id391'/'selected-checkpoints.json',dict(target=4,completed=stamps,pending=sorted(set(SELECTED)-seen)))
            if len(seen)==len(SELECTED):break
            time.sleep(45)
if __name__=='__main__':
    os.umask(0o077)
    try:watch_selected(sys.argv[1:]==['--upload'])
    except Exception as err:raise SystemExit(f'Publisher halted ({type(err).__name__})') from None
