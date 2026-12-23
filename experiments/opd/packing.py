"""Pack unrelated completions into independent FlashAttention sequences."""

import numpy as np
import torch
from pathlib import Path
import os


def assignment(lengths, world):
    # Stable longest-processing-time first. Every sampled token contributes once.
    loads = [0] * world
    picks = [[] for _ in loads]
    for idx in sorted(range(len(lengths)), key=lambda i: (-lengths[i], i)):
        r = min(range(world), key=lambda k: (loads[k], k))
        n = int(lengths[idx])
        loads[r] += n
        picks[r].append(idx)
    return picks, loads


def rebalance(batch, rank, step, group, world, dev):
    # One host, private scratch folder. Read only the ranges assigned to this learner.
    path = Path(os.environ.get("OPD_IPC") or os.environ["TMPDIR"])
    prefix = lambda r: path / f"rows-{step}-{r}"
    starts = np.cumsum([0] + [len(ids) for ids, k in batch], dtype=np.int64)
    np.save(str(prefix(rank)) + ".npy", np.concatenate([np.asarray(x, np.int32) for x, k in batch]))
    np.save(
        str(prefix(rank)) + "-idx.npy",
        np.asarray(
            [(s, e, k) for s, e, (_, k) in zip(starts[:-1], starts[1:], batch, strict=True)]
        ),
    )
    barrier = torch.ones(1, device=dev)
    group.allreduce([barrier]).wait()
    assert barrier.item() == world
    items = []
    arrays = []
    original = []
    for r in range(world):
        arrays.append(np.load(str(prefix(r)) + ".npy", mmap_mode="r"))
        ix = np.load(str(prefix(r)) + "-idx.npy")
        original.append(int(ix[-1, 1]))
        items.extend((r, int(a), int(b), int(k)) for a, b, k in ix)
    picks, loads = assignment([b - a for r, a, b, k in items], world)
    result = []
    for i in picks[rank]:
        r, a, b, k = items[i]
        result.append((arrays[r][a:b].tolist(), k))
    group.allreduce([barrier]).wait()
    assert barrier.item() == world**2
    for suf in [".npy", "-idx.npy"]:
        Path(str(prefix(rank)) + suf).unlink()
    if rank == 0:
        print("rank tokens before/after", original, loads, flush=True)
    return result


def packs(rows, limit):
    # Best fit, with no truncation. Single long sequences may exceed the packing budget.
    groups = []
    free = []
    for row in sorted(rows, key=lambda row: 1 - len(row[0])):
        n = len(row[0]) - 1
        ix = min((i for i, v in enumerate(free) if v >= n), key=free.__getitem__, default=None)
        if ix is None:
            groups.append([row])
            free.append(limit - n)
        else:
            groups[ix].append(row)
            free[ix] -= n
    return groups


def tensors(group, dev):
    ids = []
    labels = []
    positions = []
    indices = []
    cu = [0]
    maximum = 0
    for x, k in group:
        n = len(x) - 1
        assert 0 < k <= n
        indices.extend(range(cu[-1] + k - 1, cu[-1] + n))
        ids.extend(x[:-1])
        labels.extend(x[k:])
        positions.extend(range(n))
        cu.append(cu[-1] + n)
        maximum = max(n, maximum)
    cu = torch.tensor(cu, device=dev, dtype=torch.int32)
    args = dict(
        input_ids=torch.tensor([ids], device=dev),
        position_ids=torch.tensor([positions], device=dev),
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        max_length_q=maximum,
        max_length_k=maximum,
        use_cache=False,
        return_dict=True,
    )
    if len(group) == 1:
        # Match the reference unpadded single-example forward.
        args = dict(input_ids=args["input_ids"], use_cache=False, return_dict=True)
    return args, torch.tensor(indices, device=dev), torch.tensor(labels, device=dev)


@torch.no_grad()
def teacher_step(base, packed, chunk):
    args, idx, labels = packed
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=labels.is_cuda):
        h = base.model(**args).last_hidden_state[0].index_select(0, idx)
        return torch.cat(
            [
                -torch.nn.functional.cross_entropy(
                    base.lm_head(h[i : i + chunk]), labels[i : i + chunk], reduction="none"
                )
                for i in range(0, len(labels), chunk)
            ]
        )


def packed_step(base, packed, teacher, total, dev, chunk=1024, check=None):
    args, idx, labels = packed
    assert teacher.shape == labels.shape and not teacher.requires_grad
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.device(dev).type == "cuda"):
        hidden = base.model(**args).last_hidden_state[0].index_select(0, idx)
    if check:
        with (
            torch.no_grad(),
            torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.device(dev).type == "cuda"),
        ):
            ref = torch.cat(
                [
                    base.model(
                        input_ids=torch.tensor([x[:-1]], device=dev),
                        use_cache=False,
                        return_dict=True,
                    ).last_hidden_state[0, k - 1 :]
                    for x, k in check
                ]
            )
            err = (ref.float() - hidden.float()).norm() / ref.float().norm().clamp_min(1.0e-9)
            print("packed hidden relative error", err.item(), flush=True)
            if not torch.isfinite(err) or err.item() > 0.05:
                raise RuntimeError("Packed attention mismatch")
    dh = torch.empty_like(hidden)
    kl = torch.zeros((), device=dev, dtype=torch.float64)
    for i in range(0, len(labels), chunk):
        sl = slice(i, i + chunk)
        x = hidden[sl].detach().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.device(dev).type == "cuda"):
            lp = -torch.nn.functional.cross_entropy(base.lm_head(x), labels[sl], reduction="none")
        delta = lp.detach() - teacher[sl]
        kl.add_(delta.sum(dtype=torch.float64))
        ((delta * lp).sum() / total).backward()
        dh[sl].copy_(x.grad)
    hidden.backward(dh)
    return kl
