#!/bin/bash
# Reads only this experiment and NVIDIA telemetry. Never controls another job.
set -euo pipefail
umask 077
pkg=$(basename "$(dirname "$0")")
cd "$(dirname "$0")/../../results/$pkg"
exec 9>>watch.lock
flock -n 9 || exit 0
exec /usr/bin/python3 -Bu - <<'PY'
import json, time, math, statistics, re, os, subprocess
from pathlib import Path
from datetime import datetime
goal=192 if Path.cwd().name=="ifmix33" else 128
offset=0
records={}
quiet=0
faults=set()
def readnum(file,default=None):
    try:return int(Path(file).read_text().strip())
    except (ValueError,OSError):return default
def poll():
    global offset,quiet
    with open('train.log','rb') as f:
        f.seek(offset)
        while line:=f.readline():
            if not line.endswith(b'\n'):break
            offset=f.tell()
            s=line.decode(errors='replace')
            if 'CUDA out of memory' in s:faults.add('gpu_oom')
            if 'EngineDeadError:' in s:faults.add('generation_engine_failed')
            if 'failed to map segment from shared object' in s:faults.add('compiled_module_load_failed')
            match=re.search(r'\bstep:(\d+)\s+-\s+',s)
            if match and 'timing_s/step:' in s:
                m={k:float(v) for k,v in re.findall(r'([\w./_-]+):([-+]?(?:\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|nan|inf))',s)}
                records[int(match[1])]=m
    complete=max(records,default=0)
    scored=max((int(p.stem) for p in Path('scored').glob('*.json')),default=0)
    saved=readnum('checkpoints/latest_checkpointed_iteration.txt',0)
    code=readnum('exit.status')
    last=records.get(complete,{})
    recent=[r['timing_s/step'] for i,r in sorted(records.items())[-5:] if i>1]
    pid=readnum('launcher.pid',0)
    running=pid and Path(f'/proc/{pid}').exists() and code is None
    hw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],text=True,timeout=12)
    gpu=[[int(x) for x in v.split(',')] for v in hw.splitlines()]
    quiet=quiet+1 if sum(v[2] for v in gpu)==0 else 0
    alerts=sorted(faults)
    if not running and complete<goal:alerts.append('exit_before_final')
    if running and quiet>=30:alerts.append('both_gpus_idle_10min')
    if any(not math.isfinite(v) for k,v in last.items() if 'grad_norm' in k or 'reward' in k or 'loss' in k):alerts.append('numerical')
    if complete>=8 and saved<8*(complete//8):alerts.append('check_checkpoint')
    if scored:
        q=json.loads(Path(f'scored/{scored:03}.json').read_text())
        if q['code']['statuses'].get('timeout',0)>96:alerts.append('high_timeouts')
    if complete>=goal and saved!=goal:alerts.append('verify_final')
    obj=dict(time=datetime.now().isoformat(timespec='seconds'),running=bool(running),exit=code,completed=complete,scored=scored,checkpoint=saved,
        gpu_idx_mib_pct_c=gpu,eta_s=round(statistics.median(recent)*(goal-complete)) if recent else None,alerts=alerts)
    out=Path('health.tmp')
    out.write_text(json.dumps(obj));out.replace('health.json')
    with open('health.jsonl','a') as f:print(json.dumps(obj),file=f)
    return not running
while True:
    try:
        if poll():break
    except Exception as e:print(datetime.now(),type(e).__name__,str(e)[:120])
    time.sleep(20)
PY
