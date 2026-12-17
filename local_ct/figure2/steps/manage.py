"""Prepare pinned Figure 2 sets, merge verified RL checkpoints and reuse the Figure 2 judge."""
import fcntl,hashlib,json,os,sys
from pathlib import Path
from local_ct.figure2 import rl
from local_ct.figure2.merge import main as merge
from local_ct.figure2.sft import write

REPO=Path('results/figure2/rl-steps32')
PRIOR=Path('results/figure2/sft32')
R60=Path('results/figure2/rl32')
SCRATCH=Path(os.environ['TMPDIR'])/'figure2-rl-steps32'
LABELS=('base','step-10','step-30','step-50','step-60')

def bh(path):
    with Path(path).open('rb') as h:
        return hashlib.file_digest(h,'sha256').hexdigest()

def checked(label):
    assert label in LABELS
    if label=='base':
        return None
    step=int(label.split('-')[-1])
    if step==60:
        origin=rl.read(R60/'adapter.json')
        return rl.validate_parent(origin['weights'],PRIOR)
    p=SCRATCH/'adapters/checkpoints/local_value_grounded/rl'/label
    info=rl.read(p/'verified.local.json')
    assert info['stage']=='rl' and info['step']==step
    assert info['weights']==bh(p/'adapter_model.safetensors')
    assert info['config']==bh(p/'adapter_config.json')
    return p,info

def prepare(label):
    conf=checked(label)
    rl.prepare(R60,PRIOR,readonly=True)
    root=REPO/label
    root.mkdir(mode=0o700,exist_ok=True)
    for name in ('tasks.jsonl','prompts.jsonl'):
        write(root/name,(R60/name).read_bytes())
    meta=dict(rl.read(R60/'inputs.json'),stage='rl' if conf else 'base')
    write(root/'inputs.json',json.dumps(meta,sort_keys=True).encode())
    if conf:
        write(root/'adapter.json',json.dumps(conf[1],sort_keys=True).encode())
    print('Prepared',label,flush=True)
    return root,conf

def checked_digest(root,meta,stage):
    assert root.resolve().parent==REPO.resolve() and root.name in LABELS[1:]
    origin=json.loads((root/'adapter.json').read_text())
    assert meta['stage']==origin['stage']==stage=='rl'
    assert origin['step']==int(root.name.split('-')[-1]) in (10,30,50)
    return hashlib.sha256(json.dumps([meta,stage,origin],sort_keys=True).encode()).hexdigest()

def rate(label,run):
    assert label in LABELS[1:-1]
    from local_ct.figure2 import score
    score.run_digest=checked_digest
    score.main(REPO/label,run,48)

if __name__=='__main__':
    op,label=sys.argv[1:3]
    if op=='prepare':
        prepare(label)
    elif op=='merge':
        assert label in LABELS[1:]
        model=SCRATCH/'merged'/label
        model.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        with model.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            root,conf=prepare(label)
            merge(root,model,validated=conf)
            rl.verify_merge(model,conf[1])
    elif op=='score':
        rate(label,sys.argv[3:]==['--allow-paid'])
    else:
        raise SystemExit('unrecognized mode')
