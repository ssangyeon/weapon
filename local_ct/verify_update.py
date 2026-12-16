"""Check whether an exported single test update actually changed the intended SFT adapter."""
import argparse
import json
from pathlib import Path
import torch
from safetensors import safe_open

def verify(reference, trained):
    path='adapter_model.safetensors'
    n,changed,absolute=0,0,0.
    with safe_open(reference/path, framework='pt') as a, safe_open(trained/path, framework='pt') as b:
        if set(a.keys())!=set(b.keys()) or len(a.keys())!=290:
            raise ValueError('Adapter structure changed')
        for key in a.keys():
            w=a.get_tensor(key).float()
            v=b.get_tensor(key).float()
            if w.shape!=v.shape: raise ValueError(key)
            delta=(w-v).abs().max().item()
            if not 0<=delta<2e-4: raise ValueError((key,delta,'too large for one AdamW update'))
            changed+=int(delta>0)
            n+=w.numel()
            absolute=max(absolute,delta)
    if not changed: raise RuntimeError('No updated tensors')
    return dict(parameters=n,updated_tensors=changed,max_abs_difference=absolute)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sft',type=Path)
    p.add_argument('rl',type=Path)
    a=p.parse_args()
    print(json.dumps(verify(a.sft,a.rl)))
