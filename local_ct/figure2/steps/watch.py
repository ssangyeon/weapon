"""Refresh paired Figure 2 reports as whole checkpoints finish."""
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from aggregate import aggregate, REPO
from render import publish

LABELS=("base","step-10","step-30","step-50","step-60")
PAID=LABELS[1:-1]

def snapshot():
    return (
        tuple(s for s in LABELS if (REPO/s/"generation.done").is_file()),
        tuple(s for s in PAID if (REPO/s/"usage.json").is_file()),
        (REPO/"complete").is_file(),
    )

def run():
    dest=REPO/"figures"
    dest.mkdir(mode=0o700,exist_ok=True)
    os.umask(0o077)
    with (dest/"report.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        seen=None
        while True:
            stamp=snapshot()
            if stamp!=seen:
                data=aggregate()
                assert len(data["lengths"])==7*len(stamp[0])
                with TemporaryDirectory(dir=dest) as tmp:
                    path=Path(tmp)
                    publish(data,path)
                    (path/"summary.json").write_text(json.dumps(data,allow_nan=False,separators=(",",":"))+"\n")
                    for f in path.iterdir():
                        f.replace(dest/f.name)
                with (dest/"figure2-rl-steps-results.zip").open("rb") as stream:
                    digest=hashlib.file_digest(stream,"sha256").hexdigest()
                print("Verified report",stamp,digest,flush=True)
                seen=stamp
                if stamp[-1]:
                    assert stamp[:2]==(LABELS,PAID)
                    assert sum(x["unconfirmed"] for x in data["performance"])==0
                    return
            time.sleep(25)

if __name__=="__main__":
    run()
