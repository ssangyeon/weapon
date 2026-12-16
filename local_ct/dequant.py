"""Repack the pinned GPT-OSS MXFP4 weights once using the official Transformers decoder."""
from pathlib import Path
import os, json, shutil
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.integrations.mxfp4 import convert_moe_packed_tensors
from transformers import AutoConfig, AutoModelForCausalLM
src=Path('models/gpt-oss-20b')
dst=Path(os.environ['CT_MODEL'])
if dst.exists(): raise SystemExit(f'Will not overwrite {dst}')
tmp=dst.with_name(dst.name+'.tmp')
tmp.mkdir(exist_ok=True)
for f in src.iterdir():
    if f.is_file() and 'safetensors' not in f.name and f.name!='config.json': shutil.copy2(f,tmp/f.name)
cfg=json.loads((src/'config.json').read_text())
assert cfg.pop('quantization_config')['quant_method']=='mxfp4'
cfg['torch_dtype']='bfloat16'
(tmp/'config.json').write_text(json.dumps(cfg,indent=2))
with torch.device('meta'):
    ref=AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(tmp))
shapes={k:tuple(t.shape) for k,t in ref.state_dict().items()}
index=json.loads((src/'model.safetensors.index.json').read_text())['weight_map']
streams={n:safe_open(src/n,framework='pt',device='cpu') for n in set(index.values())}
def read(name):return streams[index[name]].get_tensor(name)
weight_map={}; total=0
shards=sorted(streams)
for n in shards:
    out={}
    for k,f in index.items():
        if n!=f or k.endswith('_scales'):continue
        if k.endswith('_blocks'):
            new=k.removesuffix('_blocks')
            v=convert_moe_packed_tensors(read(k).cuda(),read(new+'_scales').cuda()).cpu()
        else:new=k;v=read(k)
        assert shapes[new]==tuple(v.shape),(new,shapes[new],v.shape)
        assert v.dtype==torch.bfloat16,(new,v.dtype)
        out[new]=v;weight_map[new]=n
        total+=v.nbytes
    print('saving',n,len(out),total,flush=True)
    save_file(out,tmp/n,metadata={'format':'pt'})
assert shapes.keys()==weight_map.keys(),shapes.keys()-weight_map.keys()
(tmp/'model.safetensors.index.json').write_text(json.dumps({'metadata':{'total_size':total},'weight_map':weight_map},indent=2))
tmp.rename(dst)
print('Verified BF16 checkpoint:',len(shapes),'tensors',total,'bytes')
