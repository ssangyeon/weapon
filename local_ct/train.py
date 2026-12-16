"""DDP LoRA on the exact upstream shifted token arrays. Run via stage.sh."""
import argparse, contextlib, json, os, random, time, math
from pathlib import Path
from local_ct.sdf_schedule import sdf_batch_size
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM
from peft import LoraConfig, PeftModel, get_peft_model
from src.training.tinker_common import get_lr
from torch.nn import functional as F

class Policy(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model=model
    def forward(self,x,y,w):
        # Right padding only. Causal attention cannot see it. Mask its contribution to loss.
        base=self.model.get_base_model()
        hidden=base.model(input_ids=x,use_cache=False).last_hidden_state.flatten(0,1)
        y=y.flatten()
        w=w.flatten()
        def chunk(h,t,weights):
            logits=base.lm_head(h).float()
            return (F.cross_entropy(logits,t,reduction='none')*weights).sum()
        total=0.
        for h,t,weights in zip(hidden.split(1024),y.split(1024),w.split(1024),strict=True):
            total=total+checkpoint(chunk,h,t,weights,use_reentrant=False)
        return total

def adapter(base, path):
    if path:
        m=PeftModel.from_pretrained(base,str(path),is_trainable=True)
    else:
        cfg=LoraConfig(r=32,lora_alpha=32,lora_dropout=0.,bias='none',task_type='CAUSAL_LM',
            target_modules=['q_proj','k_proj','v_proj','o_proj','lm_head'],
            target_parameters=['mlp.experts.gate_up_proj','mlp.experts.down_proj'])
        m=get_peft_model(base,cfg)
    trainable=[(n,p) for n,p in m.named_parameters() if p.requires_grad]
    assert all('lora_' in n for n,p in trainable)
    assert sum('experts' in n for n,p in trainable)==96, 'Missing MoE adapter tensors'
    assert sum('lm_head' in n for n,p in trainable)==2
    assert sum('self_attn' in n for n,p in trainable)==192
    for _,p in trainable:
        p.data=p.data.float()
    return m

def plan(info, rows, offsets, stage, world, rank, steps, seed):
    # Same logical batches and seeded cyclic shuffle as upstream. Longest first
    # within each batch, alternating rank order to balance total tokens.
    size=info['batch_size'] if not info['smoke'] else (8 if stage=='sdf' else 16)
    if size<=0 or size%world: raise ValueError('Global batch must be divisible by world size')
    if not info['smoke'] and stage=='sdf':
        if size!=sdf_batch_size(info['arm']) or steps*size!=info['samples'] or len(offsets)!=info['samples']+1:
            raise ValueError('SDF must cover the plan exactly once with full global batches')
    order=list(range(info['samples']))
    rng=random.Random(seed)
    rng.shuffle(order)
    cursor=0
    for step in range(steps):
        batch=[]
        for _ in range(size):
            if cursor==len(order):
                rng.shuffle(order);cursor=0
            i=order[cursor];cursor+=1
            batch.append(rows[offsets[i]:offsets[i+1]])
        batch.sort(key=len,reverse=True)
        subset=[batch[k+(rank if k//world%2==0 else world-1-rank)] for k in range(0,len(batch),world)]
        yield subset,sum(map(len,batch)),sum(float(x[:,2].view(np.float32).sum()) for x in batch)

def batches(group,limit,device):
    while group:
        width=((len(group[0])+7)//8)*8
        n=max(1,min(len(group),limit//width))
        selected,group=group[:n],group[n:]
        block=np.zeros((n,width,3),dtype=np.int32)
        for i,row in enumerate(selected):block[i,:len(row)]=row
        data=torch.from_numpy(block).to(device)
        yield data[:,:,0].long(),data[:,:,1].long(),data[:,:,2].contiguous().view(torch.float32),not group

def run(stage, cache, out, init, base, args, rank, world, device):
    info=json.loads((cache/'info.json').read_text())
    assert info['stage']==stage and info['smoke']==args.smoke
    if not args.smoke: assert info['arm']==args.arm
    if stage=='sft' and not init: raise ValueError('SFT requires an SDF adapter')
    out.mkdir(parents=True,exist_ok=True)
    if (out/'final').exists(): raise RuntimeError('Refusing to replace '+str(out/'final'))
    offsets=np.load(cache/'offsets.npy')
    rows=np.memmap(cache/'tokens.bin',mode='r',dtype=np.int32).reshape(-1,3)
    assert len(rows)==offsets[-1]
    lr,warmup,seed=(3.5e-5,300,0) if stage=='sdf' else (1e-4,32,20261004)
    torch.manual_seed(seed)
    steps=info['steps']
    resume=out/'latest.json'
    start=0
    if resume.exists():
        meta=json.loads(resume.read_text())
        if meta['info']!=info or meta['init']!=str(init):raise ValueError('resume source mismatch')
        start=meta['done']; saved=out/f'step-{start}'
    if rank==0: print('Optimizer start',start,'of',steps,'adapter',saved if start else init,flush=True)
    peft=adapter(base, saved if start else init)
    peft.train()
    checkpoint_layers=[]
    if args.grad_checkpoint:
        peft.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        checkpoint_layers=[layer for layer in base.model.layers if layer.gradient_checkpointing]
        assert len(checkpoint_layers)==base.config.num_hidden_layers
    trainable=[p for p in peft.parameters() if p.requires_grad]
    if rank==0: peft.print_trainable_parameters()
    # Seeds and base weights are identical on all ranks. Only LoRA gradients cross NVLink.
    model=DDP(Policy(peft),device_ids=[rank],init_sync=False,broadcast_buffers=False,
              gradient_as_bucket_view=True,bucket_cap_mb=96)
    optim=torch.optim.AdamW(trainable,lr=lr,betas=(.9,.95),eps=1e-8,weight_decay=.01,fused=True)
    if start: optim.load_state_dict(torch.load(saved/'optimizer.pt',map_location=device,weights_only=True))
    for step,(subset,ntokens,denom) in enumerate(plan(info,rows,offsets,stage,world,rank,steps,seed)):
        if step<start: continue
        dist.barrier()
        t0=time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        rate=get_lr(lr,step,warmup,steps,'cosine')
        for group in optim.param_groups: group['lr']=rate
        optim.zero_grad(set_to_none=True)
        metric=torch.zeros((),device=device)
        for x,y,w,last in batches(subset,args.token_budget,device):
            # Keep activations for short microbatches, recompute long ones.
            for layer in checkpoint_layers:
                layer.gradient_checkpointing=x.numel()>args.no_recompute_tokens
            with contextlib.nullcontext() if last else model.no_sync():
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    loss=model(x,y,w)
                metric+=loss.detach()
                (loss*world).backward()
        dist.all_reduce(metric)
        norm=torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
        optim.step()
        torch.cuda.synchronize()
        dt=time.monotonic()-t0
        stat=torch.tensor([torch.cuda.max_memory_allocated()/2**30,dt],device=device)
        dist.all_reduce(stat,op=dist.ReduceOp.MAX)
        done=step+1
        if rank==0:
            data=dict(stage=stage,step=done,world=world,global_batch_size=len(subset)*world,lr=rate,nll=metric.item()/denom,
                      tokens=ntokens,grad_norm=norm.item(),peak_GiB=stat[0].item(),sec=stat[1].item(),
                      tokens_s=ntokens/stat[1].item())
            if not math.isfinite(data['nll']) or data['grad_norm']<=0: raise RuntimeError(data)
            print(json.dumps(data),flush=True)
            with (out/'metrics.jsonl').open('a') as f: print(json.dumps(data),file=f)
            if done==steps:
                folder=out/'final'
                peft.save_pretrained(out/'final.partial',save_embedding_layers=False)
                (out/'final.partial').rename(folder)
                temp=out/'resume_meta.tmp'
                temp.write_text(json.dumps(dict(info=info,state_path=str(folder.resolve()),sampler_path=str(folder.resolve()),
                    done=done,init=str(init)),indent=2))
                temp.replace(out/'resume_meta.json')
            elif done in info.get('save_steps',[]) or (args.save_every and done%args.save_every==0):
                folder=out/f'step-{done}'
                peft.save_pretrained(folder,save_embedding_layers=False)
                torch.save(optim.state_dict(),folder/'optimizer.pt')
                tmp=out/'latest.tmp'
                tmp.write_text(json.dumps(dict(info=info,init=str(init),done=done)))
                tmp.replace(resume)
        dist.barrier()
    del optim,model
    base=peft.unload()
    torch.cuda.empty_cache()
    return base

def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['sdf','sft','smoke'])
    p.add_argument('--arm',default=os.environ['CT_ARM'])
    p.add_argument('--token-budget',type=int,default=int(os.getenv('CT_TOKEN_BUDGET','8192')))
    p.add_argument('--grad-checkpoint',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--no-recompute-tokens',type=int,default=int(os.getenv('CT_NO_RECOMPUTE_TOKENS','4096')))
    p.add_argument('--save-every',type=int,default=0)
    p.add_argument('--test-out',type=Path)
    args=p.parse_args()
    args.smoke=args.stage=='smoke'
    rank=int(os.environ['LOCAL_RANK']); world=int(os.environ['WORLD_SIZE'])
    assert world in (1,2,4) and 0<=rank<world
    device=torch.device('cuda',rank);torch.cuda.set_device(device)
    dist.init_process_group('nccl',device_id=device)
    try:
        if rank==0:print('Loading GPT-OSS on',world,'GPUs',flush=True)
        base=AutoModelForCausalLM.from_pretrained(os.environ['CT_MODEL'],local_files_only=True,dtype=torch.bfloat16,
             device_map={'':rank},attn_implementation=os.getenv('CT_ATTN','flash_attention_4'),
             experts_implementation='grouped_mm')
        base.config.use_cache=False
        if rank==0:print('attention',base.config._attn_implementation,'experts',base.config._experts_implementation,flush=True)
        if args.smoke:
            assert args.test_out is not None
            init=None
            for stage in ('sdf','sft'):
                base=run(stage,Path('cache/test')/stage,args.test_out/stage,init,base,args,rank,world,device)
                init=args.test_out/stage/'final'
        else:
            sdf=Path('results/documents/training')/args.arm
            sft=Path('results/distillation/training')/args.arm
            out,init=(sdf,None) if args.stage=='sdf' else (sft,sdf/'final')
            run(args.stage,Path('cache/arrays')/args.arm/args.stage,out,init,base,args,rank,world,device)
    finally:
        dist.destroy_process_group()
if __name__=='__main__':main()
