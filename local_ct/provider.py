"""One explicit provider per run. No network access or credential reads at import."""
from __future__ import annotations
import argparse
import asyncio
import json
import fcntl
import os
from pathlib import Path
import stat
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
LUNA = "gpt-6-luna"
SOL = "gpt-6.2-sol"
TERRA = "gpt-6.1-terra"
OPUS = {"claude-opus-4-6","claude-opus-4-8"}
SONNET = "claude-sonnet-4-6"

def is_luna():
    name = os.getenv("CT_PROVIDER","anthropic")
    if name not in ("luna","anthropic"):
        raise ValueError("CT_PROVIDER must be luna or anthropic")
    return name=="luna"

def model_id(original):
    if original not in OPUS | {SONNET,LUNA,SOL,TERRA}:
        raise ValueError("Unrecognized external model")
    if not is_luna(): return original
    if original in (LUNA,SOL,TERRA): return original
    if original=="claude-opus-4-6" and os.getenv("CT_SDF_MODEL",SOL)==SOL: return SOL
    return LUNA

def sdf_judge_model():
    """The SDF attribution judge is independent of generation, SFT, and RL."""
    return TERRA if is_luna() else "claude-opus-4-6"

def rates(original, batch=False):
    model=model_id(original)
    price={SOL:(2.,10.),TERRA:(1.,5.),LUNA:(.1,.5), SONNET:(3.,15.), **{k:(5.,25.) for k in OPUS}}[model]
    return tuple(v*(.5 if batch else 1.) for v in price)

def require_key():
    if not is_luna():
        raise RuntimeError("Luna transport is inactive")
    if os.getenv("CT_ALLOW_BILLING")!="1":
        raise PermissionError("Use a paid launcher with --allow-paid to enable external calls")
    key=os.getenv("OPENAI_API_KEY","").strip()
    path=ROOT/"runtime/openai.key"
    if not key and path.exists():
        fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
        with os.fdopen(fd) as stream:
            s=os.fstat(stream.fileno())
            if s.st_uid!=os.geteuid() or s.st_mode&0o077 or not stat.S_ISREG(s.st_mode):
                raise PermissionError("Expected a private, owner-only OpenAI key file")
            key=stream.read(1024).strip()
    if not key or any(c.isspace() for c in key):
        raise RuntimeError("Missing OpenAI API key. Set OPENAI_API_KEY or a private runtime/openai.key.")
    return key

def guard():
    if is_luna():
        require_key()
    elif not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY required")
    effort=os.getenv("CT_LUNA_EFFORT","none") if is_luna() else None
    if effort is not None and effort not in {"none","low","medium","high","xhigh","max"}:
        raise ValueError("Bad CT_LUNA_EFFORT")
    signature=dict(provider="openai" if is_luna() else "anthropic",sdf=model_id("claude-opus-4-6"),
                   sdf_judge=sdf_judge_model(),sft=model_id("claude-opus-4-8"),rl=model_id(SONNET),
                   sdf_effort=os.getenv("CT_SDF_EFFORT","low"),other_effort=os.getenv("CT_OTHER_EFFORT","none"))
    marker=ROOT/"results/provider.json"
    marker.parent.mkdir(exist_ok=True)
    if marker.is_file():
        if json.loads(marker.read_text())!=signature:
            raise RuntimeError("Use a fresh checkout for a different provider or reasoning effort")
        return
    for key in ("documents/scripts/s1_scaffold","distillation/scripts/s01_generate_domains",
                "constitution_rl/scripts/s1_generate_reflection_questions"):
        if (marker.parent/key).exists():
            raise RuntimeError("Cannot mix existing unversioned generation outputs and new provider jobs")
    with marker.open("x") as f: json.dump(signature,f)

def record_usage(response, batch=False, root=None):
    """Keep an append-only usage ledger without prompts, replies or authorization data."""
    row=response.get("usage") or {}
    if not response.get("id") or not row: return
    details=row.get("input_tokens_details") or {}
    ids=row["input_tokens"]
    cached=details.get("cached_tokens",0) or 0
    out=row["output_tokens"]
    reported=response.get("model") or ""
    model=next((m for m in (SOL,TERRA,LUNA) if reported==m or reported.startswith(m+"-")),None)
    if model is None:
        raise ValueError("Missing or unknown response model for billing")
    ip,op=rates(model,batch=batch)
    cache_multiplier=.05 if model in (SOL,TERRA) else .10
    usd=((ids-cached)*ip+cached*ip*cache_multiplier+out*op)/1e6
    record=dict(id=response["id"],stage=os.getenv("CT_API_STAGE","unknown"),model=model,
                batch=batch,input=ids,cached=cached,output=out,estimated_usd=usd)
    path=Path(root or ROOT)/"logs/luna-usage.jsonl"
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        print(json.dumps(record),file=f,flush=True)

def summary(root=ROOT):
    path=Path(root)/"logs/luna-usage.jsonl"
    unique={}
    if path.exists():
        for line in path.read_text().splitlines():
            record=json.loads(line)
            unique[record["id"]]=record
    return dict(responses=len(unique),estimated_usd=round(sum(r["estimated_usd"] for r in unique.values()),6))

def luna_client(*,async_mode=False,max_retries=0,**kwargs):
    class LazyBatch:
        def __getattr__(self,key):
            from local_ct.luna_batch import LunaBatches
            return getattr(LunaBatches(),key)
    from local_ct.luna_transport import create,LunaError
    def submit(**params):
        for attempt in range(max_retries+1):
            try: return create(**params)
            except LunaError as error:
                if getattr(error,"status_code",0)!=429 or attempt==max_retries: raise
                time.sleep(min(60,2**attempt))
    async def asubmit(**params):
        return await asyncio.to_thread(submit,**params)
    return SimpleNamespace(messages=SimpleNamespace(create=asubmit if async_mode else submit,batches=LazyBatch()))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--guard",action="store_true")
    args=p.parse_args()
    if args.guard: guard()
    else: print(json.dumps(summary()))
