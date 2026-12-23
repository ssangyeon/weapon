"""Four-rank GPT-OSS PEFT actor. The global objective uses the Qwen driver's token denominator."""

import datetime
import math
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from core import (
    DRAWS,
    SAVE_EVERY,
    LR,
    SEED,
    STEPS,
    WORLD,
    atomic,
    check_group,
    digest,
    need,
    read,
    sha,
    unpack,
    validate,
)


def model(device, initial):
    from transformers import AutoModelForCausalLM

    from local_ct.publish import expected_keys
    from local_ct.train import adapter

    base = AutoModelForCausalLM.from_pretrained(
        os.environ["CT_MODEL"],
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_4",
        experts_implementation="grouped_mm",
        local_files_only=True,
        device_map={"": device.index},
    )
    base.config.use_cache = False
    torch.manual_seed(SEED)
    net = adapter(base, initial)
    params = weights(net)
    need(
        params.keys() == expected_keys()
        and sum(p.numel() for p in params.values()) == 376346624,
        "Expected 290 rank-32 LoRA tensors incl. expert projections and LM head",
    )
    return net


def weights(net):
    return {
        n.replace(".default.weight", ".weight"): p
        for n, p in net.named_parameters()
        if p.requires_grad
    }


def install(net, state):
    p = weights(net)
    need(state.keys() == p.keys(), "Adapter keys changed")
    with torch.no_grad():
        for k, v in p.items():
            need(
                v.shape == state[k].shape and state[k].dtype == v.dtype,
                "Adapter layout",
            )
            v.copy_(state[k])


def advantages(rewards):
    import numpy as np
    from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage

    need(len(rewards) == DRAWS)
    r = torch.tensor(rewards, dtype=torch.float32).reshape(-1, 1)
    a, _ = compute_grpo_outcome_advantage(
        r,
        torch.ones_like(r),
        np.zeros(DRAWS, dtype=np.int64),
        norm_adv_by_std_in_grpo=False,
    )
    need(torch.allclose(a, r - r.mean(), atol=1e-6), "Unexpected group normalization")
    return a.ravel().tolist()


def loss_chunk(h, head, y, old, adv):
    from verl.trainer.ppo.core_algos import compute_policy_loss_reinforce

    lp = -torch.nn.functional.cross_entropy(head(h).float(), y, reduction="none").view(
        1, -1
    )
    old = old.view_as(lp)
    w = (lp.detach() - old).exp()
    val, _ = compute_policy_loss_reinforce(
        rollout_log_prob=old,
        log_prob=lp,
        advantages=torch.full_like(lp, adv),
        response_mask=torch.ones_like(lp),
        loss_agg_mode="token-sum",
        config=SimpleNamespace(global_batch_info={}),
        rollout_is_weights=w,
    )
    return val, w.sum()


def backward(net, row, adv, total, device, chunk=1024):
    """Preserve both LM head and backbone gradients, masking all observations."""
    need(total >= validate(row) > 0)
    base = net.get_base_model()
    ids = torch.tensor(row["ids"], dtype=torch.long, device=device)
    index = torch.cat([torch.arange(i, i + n, device=device) for i, n in row["spans"]])
    old = torch.tensor(row["old"], dtype=torch.float32, device=device)
    use_cast = device.type == "cuda"
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cast):
        hidden = base.model(
            input_ids=ids[:-1].view(1, -1), use_cache=False, return_dict=True
        ).last_hidden_state[0]
    dh = torch.zeros_like(hidden)
    stats = torch.zeros(2, dtype=torch.float64, device=device)
    for ix, prev in zip(index.split(chunk), old.split(chunk), strict=True):
        h = hidden.detach().index_select(0, ix).requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cast):
            loss, w = loss_chunk(h, base.lm_head, ids[ix + 1], prev, adv)
            loss = loss / total
        # autograd.grad(loss,h) alone would drop GPT-OSS's trainable output projection.
        loss.backward()
        dh.index_copy_(0, ix, h.grad)
        stats[0] += loss.detach()
        stats[1] += w
    hidden.backward(dh)
    return stats


def local_rows(path, plan, run_id, s, rank, manifest):
    for i in sorted(map(int, manifest)):
        file = path / f"g{i:02}.dat"
        need(sha(file) == manifest[str(i)], "Changed batch")
        group = unpack(file.read_bytes())
        meta = group["meta"]
        check_group(meta, plan, s, i)
        need(group["run"] == run_id)
        if len(set(meta["rewards"])) == 1:
            need(not group["data"])
            continue
        a = advantages(meta["rewards"])
        need(len(group["data"]) == DRAWS)
        for k in range(rank, DRAWS, WORLD):
            row = group["data"][k]
            need(meta["hashes"][k] == digest(row["ids"]), "Sample checksum")
            yield row, a[k], validate(row)


def optimize(
    net, params, opt, run, path, plan, uid, s, rank, dev, checks, probe, group
):
    opt.zero_grad(set_to_none=True)
    rows = list(local_rows(path, plan, uid, s, rank, checks))
    counts = torch.tensor(
        [sum(n for _, _, n in rows), sum(n for _, a, n in rows if a != 0)], device=dev
    )
    group.allreduce([counts]).wait()
    total, nonzero = counts.tolist()
    if not total:
        need(not probe, "Probe did not produce a varying group")
        return dict(updated=False, train_tokens=0)
    stats = torch.zeros(2, dtype=torch.float64, device=dev)
    torch.cuda.reset_peak_memory_stats()
    for row, adv, n in rows:
        if adv:
            stats += backward(net, row, adv, total, dev)
    group.allreduce([stats]).wait()
    # Each rank's loss has already been divided by the GLOBAL sampled-token count.
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        group.allreduce([p.grad]).wait()
    norm = torch.nn.utils.clip_grad_norm_(
        params, float("inf"), error_if_nonfinite=True
    ).item()
    loss, ratios = stats.tolist()
    need(
        math.isfinite(loss) and math.isfinite(ratios) and nonzero > 0,
        "Non-finite objective",
    )
    if not probe:
        opt.step()
    opt.zero_grad(set_to_none=True)
    return dict(
        updated=not probe,
        train_tokens=total,
        loss=loss,
        grad_norm=norm,
        mean_importance=ratios / nonzero,
        peak_gib=torch.cuda.max_memory_allocated() / (1 << 30),
    )


def factors(net):
    return {k: v.detach().cpu().contiguous() for k, v in weights(net).items()}


def publish(state, dest):
    from safetensors.torch import save_file

    tmp = dest.with_suffix(".tmp")
    save_file(state, str(tmp), metadata={"format": "pt"})
    tmp.replace(dest)


def export(run, state, uid, step):
    from local_ct.publish import public_config, weight_hashes

    folder = run / ("final" if step == STEPS else f"checkpoints/step-{step:03}")
    folder.mkdir(exist_ok=True, parents=True)
    dst = folder / "adapter_model.safetensors"
    cfg = folder / "adapter_config.json"
    if (folder / "verified.json").is_file():
        proof = read(folder / "verified.json")
        need(
            proof["run"] == uid
            and proof["step"] == step
            and proof["sha"] == sha(dst)
            and proof["config"] == sha(cfg),
            "Checkpoint mismatch",
        )
        return
    publish(state, dst)
    from local_ct.publish import BASE, MODULES, PARAMETERS, encode

    cfg.write_bytes(
        encode(
            dict(
                base_model_name_or_path=BASE,
                peft_type="LORA",
                task_type="CAUSAL_LM",
                inference_mode=True,
                r=32,
                lora_alpha=32,
                lora_dropout=0.0,
                bias="none",
                target_modules=MODULES,
                target_parameters=PARAMETERS,
            )
        )
    )
    need(
        cfg.read_bytes() == public_config(cfg.resolve()),
        "Invalid adapter configuration",
    )
    atomic(
        folder / "verified.json",
        dict(sha=weight_hashes(dst.resolve())[0], step=step, run=uid, config=sha(cfg)),
        fixed=True,
    )


def commit(run, net, opt, uid, step, metrics):
    state = factors(net)
    tmp = run / "recovery.tmp"
    torch.save(
        dict(run=uid, step=step, model=state, opt=opt.state_dict(), metrics=metrics),
        tmp,
    )
    tmp.replace(run / "recovery.pt")
    if step % SAVE_EVERY == 0:
        export(run, state, uid, step)
    atomic(run / "updates" / f"{step:03}.json", metrics, fixed=True)


def restore(run, net, opt, uid, rank):
    path = run / "recovery.pt"
    if not path.exists():
        need(not list((run / "updates").glob("*.json")), "Missing recovery state")
        return 0
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    s = ck["step"]
    need(
        ck["run"] == uid and 0 < s <= STEPS and ck["metrics"]["step"] == s,
        "Unexpected recovery",
    )
    install(net, ck["model"])
    opt.load_state_dict(ck["opt"])
    if rank == 0:
        if s % SAVE_EVERY == 0:
            export(run, ck["model"], uid, s)
        atomic(run / "updates" / f"{s:03}.json", ck["metrics"], fixed=True)
    return s


def training_group(tmp, rank, device):
    # vLLM owns the TP=1 default process group on each device. Never touch it.
    store = dist.FileStore(str(tmp / "actor-store"), WORLD)
    timeout = datetime.timedelta(hours=3)
    store.set_timeout(timeout)
    group = dist.ProcessGroupNCCL(store, rank, WORLD, timeout)
    check = torch.tensor([rank + 1], device=device)
    group.allreduce([check]).wait()
    need(check.item() == WORLD * (WORLD + 1) // 2, "Actor collective mismatch")
    return group


@torch.no_grad()
def agree(group, params, initial=False):
    """Broadcast on init. Verify all tensors coincide before any commit or re-sync."""
    opts = dist.BroadcastOptions()
    opts.rootRank, opts.rootTensor = 0, 0
    if initial:
        for p in params:
            group.broadcast([p.data], opts).wait()
        return
    flags = []
    for p in params:
        ref = p.detach().clone()
        group.broadcast([ref], opts).wait()
        flags.append(((p == ref) & torch.isfinite(p)).all())
    ok = torch.stack(flags).all().long().reshape(1)
    group.allreduce([ok]).wait()
    need(ok.item() == WORLD, "Unequal or non-finite adapter tensors")


def setup(args, dev):
    tmp, run = Path(args["tmp"]), Path(args["run"])
    rank = args["rank"]
    group = training_group(tmp, rank, dev)
    net = model(dev, args["initial"])
    net.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    params = list(weights(net).values())
    opt = torch.optim.AdamW(
        params, lr=LR, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0, fused=True
    )
    start = restore(run, net, opt, args["uid"], rank)
    agree(group, params, initial=True)
    return group, net, params, opt, start
