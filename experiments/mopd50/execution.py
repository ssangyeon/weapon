"""Single-node synchronization, reproducible launch settings, and rollout configuration."""

import os
import torch
import hashlib
from pathlib import Path


def config():
    d = dict(
        seqs=int(os.getenv("OPD_SEQS", "384")),
        budget=int(os.getenv("OPD_TOKENS", "16384")),
        kv=int(os.getenv("OPD_KV_GIB", "48")),
        chunk=int(os.getenv("OPD_HEAD", "1024")),
        graph=os.getenv("OPD_GRAPH", "1") == "1",
        experts=os.getenv("OPD_FOLD", "1") == "1",
    )
    assert (
        1 <= d["seqs"] <= 384
        and 1024 <= d["budget"] <= 32768
        and 8 <= d["kv"] <= 52
        and 128 <= d["chunk"] <= 2048
    )
    from recipe import GROUP, NAME, fingerprints, DATA_SHA

    d.update(
        packed=os.getenv("OPD_PACK", "0") == "1",
        group=GROUP,
        teachers=fingerprints(),
        student=NAME,
        data_sha256=DATA_SHA,
    )
    assert d["seqs"] <= 48 * GROUP
    return d


def signature():
    bits = hashlib.sha256(str(config()).encode())
    for f in sorted(Path(__file__).parent.glob("*.py")) + list(
        sorted(Path(__file__).parent.glob("*.sh"))
    ):
        if not f.name.startswith("."):
            bits.update(f.read_bytes())
    return bits.hexdigest()


def options(d):
    kw = dict(
        max_num_seqs=d["seqs"],
        max_num_batched_tokens=8192,
        enable_chunked_prefill=True,
        kv_cache_memory_bytes=d["kv"] << 30,
        enforce_eager=not d["graph"],
    )
    if d["graph"]:
        from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

        sizes = sorted(
            set(
                [n for n in [1, 2, 4, 8, 16, 24, *range(32, 385, 16)] if n <= d["seqs"]]
                + [d["seqs"]]
            )
        )
        kw.update(
            compilation_config=CompilationConfig(
                mode=CompilationMode.NONE,
                cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
                cudagraph_capture_sizes=sizes,
                max_cudagraph_capture_size=d["seqs"],
            )
        )
    return kw


def buckets(ps):
    current = []
    n = 0
    for p in ps:
        if current and n + p.numel() > 32 * 1024 * 1024:
            yield current
            current = []
            n = 0
        current.append(p)
        n += p.numel()
    if current:
        yield current


@torch.no_grad()
def reduce(group, params):
    # NCCL sums across ranks. Each local loss was divided by global token count.
    for bucket in buckets(params):
        if any(p.grad is None for p in bucket):
            raise RuntimeError("Missing LoRA gradients")
        flat = torch.cat([p.grad.reshape(-1) for p in bucket])
        group.allreduce([flat]).wait()
        for p, g in zip(bucket, flat.split([p.numel() for p in bucket]), strict=True):
            p.grad = g.view_as(p)


@torch.no_grad()
def agree(group, params, world, initial=False):
    import torch.distributed as dist

    opts = dist.BroadcastOptions()
    opts.rootRank, opts.rootTensor = 0, 0
    flags = []
    for bucket in buckets(params):
        local = torch.cat([p.detach().reshape(-1) for p in bucket])
        ref = local if initial else local.clone()
        group.broadcast([ref], opts).wait()
        if initial:
            for p, src in zip(bucket, ref.split([p.numel() for p in bucket]), strict=True):
                p.copy_(src.view_as(p))
        flags.append(((ref == local) & torch.isfinite(ref)).all())
    flag = torch.stack(flags).all().long().reshape(1)
    group.allreduce([flag]).wait()
    if flag.item() != world:
        raise RuntimeError("Unequal or non-finite adapter replicas")
