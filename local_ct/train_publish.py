"""Run supervised stages and queue saved PEFT checkpoints to the approved Hugging Face repo."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from local_ct.publish import ARMS, STAGES, scan, REPO

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("arm", choices=ARMS)
    a = parser.parse_args()
    from huggingface_hub import get_token
    can_upload = bool(get_token())
    if not can_upload:
        print(f"No server Hugging Face login. Will keep checkpoints locally until upload to {REPO}.", flush=True)
    env = os.environ.copy()
    for key in ("ANTHROPIC_API_KEY","TINKER_API_KEY","OPENAI_API_KEY"):
        env.pop(key, None)
    publish_env = {**env,"HF_HUB_OFFLINE":"0"}
    for key in ("HF_TOKEN","HUGGING_FACE_HUB_TOKEN"):
        env.pop(key,None)
    env["HF_HUB_OFFLINE"]="1"
    command=[os.environ["TRAIN_PY"],"-m","torch.distributed.run","--standalone","--nproc-per-node=4",
             "-m","local_ct.train",a.stage,"--arm",a.arm]
    attempted = set()
    failed = []
    train = subprocess.Popen(command,env=env)
    try:
        while True:
            status=train.poll()
            if can_upload:
                for path,_ in scan(a.arm,a.stage):
                    if path in attempted: continue
                    attempted.add(path)
                    cmd=[sys.executable,"-m","local_ct.publish","--stage",a.stage,"--arm",a.arm,
                         "--checkpoint",path.name,"--upload"]
                    for delay in (0,10,30):
                        time.sleep(delay)
                        if subprocess.run(cmd,env=publish_env).returncode==0: break
                    else: failed.append(path.name)
            if status is not None: break
            try: train.wait(timeout=10)
            except subprocess.TimeoutExpired: pass
    finally:
        if train.poll() is None:
            train.terminate()
            train.wait()
    if failed or not can_upload:
        print("Pending HF sync. After login run:",sys.executable,"-m local_ct.publish --arm",a.arm,"--upload",flush=True)
    return status

if __name__=="__main__":
    raise SystemExit(main())
