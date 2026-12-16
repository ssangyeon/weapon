"""Train and evaluate one policy. Launched by dispatch with only one visible GPU."""
import argparse
from contextlib import contextmanager
import fcntl
from functools import partial
import math
import os
from pathlib import Path
import time

from experiments.rlvr_five.train import load_data, advantages, PROTOCOL
from .plan import (RL, BASE, DATA, OUT, Codec, require, sha, read, save, fingerprint,
                   design, check_offline, identity as job_identity)
from .engine import create_actor, generate, make_engine, reference_sums, trainable, update
from .evaluate import evaluate


def rollout_batch(prompts, seed, start):
    return [dict(prompt=prompts[j],seed=seed+8*j+k,max_tokens=8192-len(prompts[j]))
            for j in range(start,min(start+16,len(prompts))) for k in range(8)]


def make_records(requests, seqs, rows, start, codec):
    records = []
    for i,(req,seq) in enumerate(zip(requests,seqs,strict=True)):
        label = rows[start+i//8]["messages"][1]["content"]
        visible = codec.answer(seq["tokens"],seq["stop_reason"])
        require(len(seq["tokens"]) == len(seq["logprobs"]) > 0, "Behavior token mismatch")
        records.append(dict(all=req["prompt"]+seq["tokens"],prefix=len(req["prompt"]),
                            logprobs=seq["logprobs"],reward=int(visible is not None and visible.strip()==label),
                            closed=visible is not None, clipped=seq["stop_reason"]=="length"))
    return records


def credit(records, beta, log_ratios):
    require(len(records)==len(log_ratios) and len(records)%8==0,"Unexpected group size")
    keep, groups = [], []
    for j in range(0,len(records),8):
        group = records[j:j+8]
        r = [item["reward"] for item in group]
        d = log_ratios[j:j+8]
        a = advantages(r,d,beta)
        for rec, weight in zip(group,a,strict=True):
            rec["advantage"] = weight
        if any(a):
            keep.extend(group)
        groups.append(dict(rewards=r,log_ratios=d,advantages=a))
    return keep or records[:1],groups


def step(engine, actor, optim, codec, run, rows, prompts, start, character):
    reqs = rollout_batch(prompts,run["training_seed"],start)
    t0 = time.monotonic()
    seqs = generate(engine,reqs,training=True)
    records = make_records(reqs,seqs,rows,start,codec)
    t1 = time.monotonic()
    ref = run["reference"]
    # At initialization the model and its own frozen parent coincide exactly.
    if ref == "none" or (start == 0 and run["initial"] == ref):
        ratios = [0.0]*len(seqs)
    else:
        sums = reference_sums(actor,records,ref,character)
        ratios = [math.fsum(s["logprobs"])-b for s,b in zip(seqs,sums,strict=True)]
    train, groups = credit(records,run["beta"],ratios)
    t2 = time.monotonic()
    metrics = update(actor,optim,train)
    metrics.update(ref_seconds=t2-t1, sample_seconds=t1-t0, update_seconds=time.monotonic()-t2)
    return dict(step=1+start//16, prompt_start=start, draws=len(seqs),
                seed_min=reqs[0]["seed"], seed_max=reqs[-1]["seed"], groups=groups,
                generated=sum(len(s["tokens"]) for s in seqs),
                mean_reward=sum(r["reward"] for r in records)/len(seqs),
                closed=sum(r["closed"] for r in records),clipped=sum(r["clipped"] for r in records),
                active_groups=sum(any(g["advantages"]) for g in groups),metrics=metrics)


def save_restart(path, run_id, actor, optim, step_num):
    import torch
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(".partial")
    torch.save(dict(run_id=run_id,step=step_num,model={k:v.detach() for k,v in trainable(actor).items()},
                    optim=optim.state_dict(),rng=torch.random.get_rng_state(),
                    gpu_rng=torch.cuda.get_rng_state()),tmp)
    tmp.replace(path)


def restore(path, run_id, actor, optim):
    import torch
    if not path.exists():
        return 0
    state = torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    require(state["run_id"]==run_id and 0<state["step"]<33, "Invalid restart")
    params = trainable(actor)
    require(state["model"].keys()==params.keys(),"Invalid checkpoint keys")
    with torch.no_grad():
        for name,p in params.items():
            p.copy_(state["model"][name])
    optim.load_state_dict(state["optim"])
    torch.random.set_rng_state(state["rng"])
    torch.cuda.set_rng_state(state["gpu_rng"])
    return state["step"]


def export(actor,dest,run_id):
    from local_ct.publish import weight_hashes, public_config
    from safetensors.torch import save_file
    final = dest/"adapter"
    final.mkdir(exist_ok=True)
    weights = final/"adapter_model.safetensors"
    tmp = final/"weights.partial"
    params = {k:p.detach().cpu().contiguous() for k,p in trainable(actor).items()}
    save_file(params,str(tmp),metadata={"format":"pt"})
    ident = weight_hashes(tmp.resolve())[0]
    config = final/"adapter_config.json"
    config.write_bytes(public_config((RL/"final/adapter_config.json").resolve()))
    tmp.replace(weights)
    save(final/"verified.json",dict(policy=ident,run_id=run_id,steps=33,
                                  config=sha(config),draws=4200,parameters=376346624),immutable=True)
    return ident


def learn(engine, actor, codec, run, dest, run_id):
    import torch
    from safetensors.torch import load_file
    from .sync import sync
    rows=load_data()
    prompts = [codec.render([r["messages"][0]]) for r in rows]
    require(fingerprint(prompts)==read(DATA/"plan.json")["serialized_training"],"Training prompt drift")
    params = trainable(actor)
    optim = torch.optim.AdamW(params.values(),lr=PROTOCOL["learning_rate"],betas=tuple(PROTOCOL["betas"]),
                              eps=PROTOCOL["eps"],weight_decay=0.0,fused=True)
    character = None
    if run["reference"] == "character":
        character = load_file(str(RL/"final/adapter_model.safetensors"),device="cpu")
        require(character.keys()==params.keys(),"Character reference keys differ")
    # One rolling private restart per job in node-local scratch.
    restart = Path(os.environ["TMPDIR"])/"ossrlvr-restarts"/(run_id+".pt")
    finished = restore(restart,run_id,actor,optim)
    if finished:
        require(all((dest/"steps"/f"{i:02}.json").is_file() for i in range(1,finished+1)),
                "Incomplete resume history")
    sync(engine,actor,verify_base=True)
    for i in range(finished,33):
        torch.cuda.reset_peak_memory_stats()
        rec = step(engine,actor,optim,codec,run,rows,prompts,i*16,character)
        rec["metrics"]["gpu_peak_gib"] = torch.cuda.max_memory_allocated()/(1<<30)
        rec["run_id"] = run_id
        save(dest/"steps"/f"{i+1:02}.json", rec)
        print(f'Step {i+1}/33 reward={rec["mean_reward"]:.4f} draws={rec["draws"]} '
              f'closed={rec["closed"]} ratio={rec["metrics"]["importance_mean"]:.4f}',flush=True)
        if (i+1)%4==0:
            save_restart(restart,run_id,actor,optim,i+1)
        sync(engine,actor)
    all_steps = [read(dest/"steps"/f"{i:02}.json") for i in range(1,34)]
    require(all(r["run_id"]==run_id and r["step"]==i and r["draws"]==(104 if i==33 else 128)
                and r["seed_min"]==run["training_seed"]+128*(i-1)
                and r["seed_max"]==r["seed_min"]+r["draws"]-1 for i,r in enumerate(all_steps,1)),
            "Unverified optimizer schedule")
    require(sum(r["draws"] for r in all_steps)==4200,"Incomplete sampling")
    ident=export(actor,dest,run_id)
    restart.unlink(missing_ok=True)
    return ident


def train_and_score(index):
    import torch
    from .sync import sync
    from local_ct.publish import weight_hashes
    check_offline()
    require(torch.cuda.device_count()==1 and "B200" in torch.cuda.get_device_name(0), "Expected one B200")
    plan, parent = read(DATA/"plan.json"),read(DATA/"parent.json")
    require(plan["policies"]==design() and parent["plan"]==fingerprint(plan),"Run plan changed")
    run=plan["policies"][index]
    seed,model=run["training_seed"],run["model"]
    dest=OUT/model/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    lock = (dest/"job.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    identity=job_identity(run,parent,plan,dest)
    run_id=fingerprint(identity)
    save(dest/"job.json",identity,immutable=True)
    require(sha(RL/"final/adapter_model.safetensors")==parent["character"],"Character changed")
    codec=Codec()
    print("Start",model,seed,"local-only",flush=True)
    engine=make_engine()
    actor=None
    if seed=="fixed" and run["initial"]=="base":
        ident=fingerprint(plan["base_files"])
    elif seed=="fixed":
        actor=create_actor(42,RL/"final")
        sync(engine,actor,verify_base=True)
        ident=parent["character"]
    elif (dest/"adapter/verified.json").is_file():
        saved = read(dest/"adapter/verified.json")
        ident = weight_hashes((dest/"adapter/adapter_model.safetensors").resolve())[0]
        require(saved["policy"]==ident and saved["run_id"]==run_id
                and sha(dest/"adapter/adapter_config.json")==saved["config"],"Invalid final")
        actor=create_actor(seed,dest/"adapter")
        sync(engine,actor,verify_base=True)
    else:
        path = RL/"final" if run["initial"]=="character" else None
        actor=create_actor(seed,path)
        ident=learn(engine,actor,codec,run,dest,run_id)
    del actor
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    print("Sampling held-out items", model,seed,flush=True)
    result=evaluate(model,seed,dest,partial(generate,engine),codec,policy_id=ident)
    require(read(dest/"evaluation.json")["sha256"]==sha(dest/"item-results.csv.gz"),"Evaluation checksum")
    save(dest/"done.json",dict(run_id=run_id,policy=ident,scores=result,
                               evaluation=sha(dest/"evaluation.json")),immutable=True)
    print("Completed",model,seed,result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("index",type=int,choices=range(57))
    args=p.parse_args()
    train_and_score(args.index)

