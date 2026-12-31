"""GPT-OSS-20B OPD on fresh student trajectories with three frozen domain teachers."""

import os
import json
from pathlib import Path
from packing import rebalance, packs, packed_step, teacher_step, tensors
from experts import folded, compare_layer
from execution import config, signature, options, reduce, agree
from recipe import (
    BASE,
    NAME,
    GROUP,
    EVERY,
    SEED,
    STEPS,
    PROMPTS,
    WORLD,
    OUT,
    IF_DIR,
    TEACHERS,
    MAX_NEW,
    requests,
    validate,
    digest,
)
from contextlib import contextmanager
import tempfile


def objective(s, t):
    # Sampled reverse KL with the prefix distribution held fixed.
    return ((s - t).detach() * s).sum()


def test():
    import torch

    x = torch.tensor([0.3, -0.4, 0.7], dtype=torch.float64, requires_grad=True)
    s = x.log_softmax(-1)
    t = torch.tensor([-0.8, 0.5, 0.1], dtype=x.dtype).log_softmax(-1)
    exact = (s.exp() * (s - t)).sum()
    approx = sum(p.detach() * objective(a, b) for p, a, b in zip(s.exp(), s, t))
    torch.testing.assert_close(
        torch.autograd.grad(exact, x, retain_graph=True)[0], torch.autograd.grad(approx, x)[0]
    )
    assert objective(s, s).item() == 0
    print("Reverse KL gradient test passed")


import torch
import torch.distributed as dist
import datetime
import time
import shutil
import sys
from safetensors.torch import load_file, save_file
from opd_sync import sync


def need(c, msg="validation failed"):
    if not c:
        raise RuntimeError(msg)


def model(device):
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
    net = adapter(base, None)
    params = weights(net)
    need(
        params.keys() == expected_keys() and sum(p.numel() for p in params.values()) == 376346624,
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
            need(v.shape == state[k].shape and state[k].dtype == v.dtype, "Adapter layout")
            v.copy_(state[k])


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


@contextmanager
def fixed_teacher(net, fixed):
    # Student and teacher have identical frozen BF16 backbones. Copy only
    # LoRA parameters on-device, preserving Adam's parameter references.
    student = weights(net)
    backup = {k: v.detach().clone() for k, v in student.items()}
    mode = net.training
    try:
        net.eval()
        with torch.no_grad():
            install(net, fixed)
            yield
    finally:
        install(net, backup)
        net.train(mode)


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, allow_nan=False, indent=2))
    temp.replace(path)


def save(net, opt, out, record, stamp):
    step = record["step"]
    folder = Path(tempfile.mkdtemp(prefix=f".partial-{step}-", dir=out))
    shutil.copyfile(IF_DIR / "adapter_config.json", folder / "adapter_config.json")
    path = folder / "adapter_model.safetensors"
    state = {k: v.detach().cpu().contiguous() for k, v in weights(net).items()}
    save_file(state, str(path), metadata={"format": "pt"})
    check = load_file(str(path))
    need(check.keys() == state.keys() and all(torch.equal(check[k], v) for k, v in state.items()))
    torch.save(opt.state_dict(), folder / "optimizer.pt")
    atomic_json(
        folder / "run.json",
        dict(
            step=step,
            signature=stamp,
            metrics=record,
            config=config(),
            adapter_sha256=digest(path),
            optimizer_sha256=digest(folder / "optimizer.pt"),
        ),
    )
    folder.rename(out / f"step-{step}")
    print("SAVED", step, flush=True)


def restore(net, opt, path, step, stamp):
    info = json.loads((path / "run.json").read_text())
    need(info["signature"] == stamp and info["step"] == step, "Resume settings changed")
    install(net, load_file(str(path / "adapter_model.safetensors")))
    opt.load_state_dict(torch.load(path / "optimizer.pt", map_location="cpu", weights_only=True))
    need(len(opt.state) == len(weights(net)), "Incomplete optimizer state")


def worker(rank, rows, smoke, stamp, last):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)
    from vllm import LLM, SamplingParams

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    need(torch.cuda.device_count() == 1 and "B200" in torch.cuda.get_device_name())
    d = config()
    llm = LLM(
        model=str(BASE),
        dtype="bfloat16",
        tensor_parallel_size=1,
        distributed_executor_backend="uni",
        generation_config="vllm",
        max_model_len=10240,
        seed=SEED + rank,
        enable_prefix_caching=True,
        moe_backend="triton",
        disable_log_stats=True,
        **options(d),
    )
    cfg = llm.llm_engine.vllm_config
    need(cfg.scheduler_config.max_num_seqs == d["seqs"])
    if d["graph"]:
        from vllm.config import CUDAGraphMode

        need(cfg.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY)
        need(d["seqs"] in cfg.compilation_config.cudagraph_capture_sizes)
    group = training_group(Path(os.environ["OPD_STORE_DIR"]), rank, dev)
    net = model(dev)
    zero = [torch.count_nonzero(p.detach()) for k, p in weights(net).items() if "lora_B" in k]
    need(len(zero) == 145 and torch.stack(zero).sum().item() == 0, "Pristine base probe failed")
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = list(weights(net).values())
    opt = torch.optim.AdamW(params, lr=3e-5, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    if last:
        restore(net, opt, OUT / f"step-{last}", last, stamp)
    teachers = {
        k: load_file(str(v / "adapter_model.safetensors"), device="cuda:0")
        for k, v in TEACHERS.items()
    }
    for state in teachers.values():
        need(all(torch.isfinite(v).all().item() for v in state.values()))
    agree(group, params, WORLD, initial=True)
    if rank == 0:
        print(
            "MODE",
            "smoke" if smoke else "train",
            "resume",
            last,
            "student",
            NAME,
            "teachers",
            TEACHERS,
            d,
            flush=True,
        )
    for step in range(last + 1, 3 if smoke else STEPS + 1):
        torch.cuda.reset_peak_memory_stats(dev)
        start = time.monotonic()
        sync(llm, net.eval(), verify_base=(step == last + 1))
        req = list(requests(rows, step, rank, smoke))
        if smoke and step == 1:
            tiny = min(req, key=lambda p: len(p[0]))[0]
            probe = llm.generate(
                [dict(prompt_token_ids=tiny) for _ in range(d["seqs"])],
                SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True, detokenize=False),
                use_tqdm=False,
            )
            need(len(probe) == d["seqs"] and all(len(o.outputs[0].token_ids) == 4 for o in probe))
            del probe
        prompts = [dict(prompt_token_ids=x) for x, _, _ in req]
        sampling = [
            SamplingParams(
                temperature=1.0,
                top_p=1.0,
                top_k=-1,
                max_tokens=32 if smoke else MAX_NEW,
                seed=seed,
                stop_token_ids=rows[0]["stops"],
                ignore_eos=True,
                detokenize=False,
            )
            for x, seed, _ in req
        ]
        outputs = llm.generate(prompts, sampling_params=sampling, use_tqdm=False)
        batch = []
        for (ids, _, domain), o in zip(req, outputs, strict=True):
            y = list(o.outputs[0].token_ids)
            need(y and o.outputs[0].finish_reason in ("stop", "length"))
            batch.append((ids + y, len(ids)))
        del outputs, o
        nrows = len(batch) * WORLD
        need(nrows == (12 if smoke else GROUP * PROMPTS))
        count = torch.tensor(
            [sum(len(x) - k for x, k in batch), sum(len(x) - k == MAX_NEW for x, k in batch)],
            device=dev,
        )
        group.allreduce([count]).wait()
        total, clipped = count.tolist()
        generated = time.monotonic()
        # Rebalance independently so a teacher never sees a different domain.
        jobs = []
        routes = []
        for j, key in enumerate(TEACHERS):
            local = [pair for pair, r in zip(batch, req, strict=True) if r[2] == key]
            part = rebalance(local, rank, step * 3 + j, group, WORLD, dev)
            blocks = packs(part, d["budget"]) if d["packed"] else [[r] for r in part]
            jobs.extend(blocks)
            routes.extend([key] * len(blocks))
        inputs = [tensors(job, dev) for job in jobs]
        tokens = torch.tensor(
            [sum(map(len, jobs)), sum(pack[2].numel() for pack in inputs)], device=dev
        )
        group.allreduce([tokens]).wait()
        need(tokens.tolist() == [nrows, total], "packing changed global batch")
        if rank == 0:
            print("generated", step, total, "tokens", len(jobs), "packs on GPU 0", flush=True)
        # Second disposable update also tests memory after Adam has allocated
        # its moments. This pack includes the maximum legal response length.
        if smoke and step == 2:
            sample = req[0][0]
            probe_ids = (sample * (10240 // len(sample) + 1))[:10240]
            probe = [(probe_ids, 2048)]
            spare = d["budget"] - (len(probe_ids) - 1)
            while d["packed"] and spare > 0:
                n = min(spare, MAX_NEW)
                probe.append((probe_ids[: n + 1], 1))
                spare -= n
            inputs.append(tensors(probe, dev))
            jobs.append(probe)
            routes.append("code")
        if smoke and step == 1 and d["experts"]:
            compare_layer(net.get_base_model().model.layers[0].mlp.experts, dev)
        net.train()
        actor = net.get_base_model()
        if smoke:
            old = [p.detach().clone() for p in params]
        targets = [None] * len(inputs)
        for key, fixed in teachers.items():
            chosen = [j for j, r in enumerate(routes) if r == key]
            need(chosen, "Missing domain")
            with fixed_teacher(net, fixed), folded(net, d["experts"]):
                for j in chosen:
                    targets[j] = teacher_step(actor, inputs[j], d["chunk"])
                if smoke:
                    need(all(torch.equal(p, fixed[k]) for k, p in weights(net).items()))
                    print("Verified teacher", key, rank, flush=True)
        need(all(x is not None and not x.requires_grad for x in targets))
        if smoke:
            need(
                all(torch.equal(x, p) for x, p in zip(old, params, strict=True)), "Student changed"
            )
            del old
        torch.cuda.synchronize(dev)
        scored = time.monotonic()
        kl = torch.zeros((), dtype=torch.float64, device=dev)
        per_domain = torch.zeros((3, 2), dtype=torch.float64, device=dev)
        with folded(net, d["experts"]):
            if smoke and step == 2:
                probe_target = targets.pop()
                probe_kl = packed_step(
                    actor, inputs.pop(), probe_target, probe_target.numel(), dev, d["chunk"]
                )
                jobs.pop()
                need(torch.isfinite(probe_kl).item(), "Long-context probe failed")
                print("PASS 2048+8192 memory probe on rank", rank, flush=True)
                opt.zero_grad(set_to_none=True)
            for j, (pack, t) in enumerate(zip(inputs, targets, strict=True)):
                contribution = packed_step(
                    actor, pack, t, total, dev, d["chunk"], check=jobs[j] if smoke else None
                )
                i = list(TEACHERS).index(routes[j])
                per_domain[i, 0] += contribution
                per_domain[i, 1] += t.numel()
                kl += contribution
        group.allreduce([per_domain]).wait()
        group.allreduce([kl]).wait()
        need(per_domain[:, 1].sum().item() == total)
        detail = {
            k: dict(tokens=int(n), sampled_kl=v / n)
            for k, (v, n) in zip(TEACHERS, per_domain.tolist())
        }
        reduce(group, params)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
        need(norm > 0 and torch.isfinite(kl).item(), "Invalid update")
        opt.step()
        opt.zero_grad(set_to_none=True)
        agree(group, params, WORLD)
        if rank == 0:
            record = dict(
                step=step,
                domains=detail,
                rollouts=nrows,
                response_tokens=total / nrows,
                clipped=clipped,
                clipped_pct=100 * clipped / nrows,
                grad_norm=norm,
                sampled_kl=kl.item() / total,
                tokens=total,
                generation_s=generated - start,
                pack_and_teacher_s=scored - generated,
                update_s=time.monotonic() - scored,
                elapsed_s=time.monotonic() - start,
                peak_gib=torch.cuda.max_memory_allocated(dev) / 2**30,
            )
            print("PROBE" if smoke else "UPDATE", json.dumps(record), flush=True)
            if not smoke:
                atomic_json(OUT / f"metrics-{step}.json", record)
                if step % EVERY == 0:
                    save(net, opt, OUT, record, stamp)
        del inputs, targets, jobs, batch
        group.allreduce([count]).wait()


def main():
    mode = sys.argv[1]
    need(mode in ("train", "smoke"))
    rows = validate()
    stamp = signature()
    smoke = mode == "smoke"
    marker = Path(os.environ["OP"]) / (os.environ["RUN_NAME"] + ".smoke.ok")
    last = 0
    if smoke:
        marker.unlink(missing_ok=True)
    else:
        need(marker.is_file() and marker.read_text() == stamp, "Smoke required")
        OUT.mkdir(parents=True, exist_ok=True)
        run = OUT / "recipe.json"
        if run.exists():
            need(json.loads(run.read_text())["signature"] == stamp, "Use matching training config")
        else:
            need(not any(OUT.iterdir()), "Unrecognized run directory")
            atomic_json(
                run,
                dict(
                    signature=stamp,
                    config=config(),
                    teachers={k: str(v) for k, v in TEACHERS.items()},
                    student_init=str(BASE),
                    prompts=PROMPTS,
                    steps=STEPS,
                    response_cap=MAX_NEW,
                    lr=3e-5,
                    seed=SEED,
                ),
            )
        last = max(
            [0] + [i for i in range(EVERY, STEPS + 1, EVERY) if (OUT / f"step-{i}").is_dir()]
        )
        if last:
            folder = OUT / f"step-{last}"
            receipt = json.loads((folder / "run.json").read_text())
            need(receipt["signature"] == stamp and receipt["step"] == last)
            for filename, key in [
                ("adapter_model.safetensors", "adapter_sha256"),
                ("optimizer.pt", "optimizer_sha256"),
            ]:
                need(digest(folder / filename) == receipt[key], "Checkpoint integrity check failed")
        required = ((STEPS - last) // EVERY) * 3 * 376346624 * 4
        need(shutil.disk_usage(OUT).free >= required, "Insufficient checkpoint space")
        if last == STEPS:
            print("Already complete")
            return
    torch.multiprocessing.spawn(worker, args=(rows, smoke, stamp, last), nprocs=WORLD)
    if smoke:
        need(signature() == stamp)
        marker.write_text(stamp)
        print("PASS two disposable smoke updates. No training checkpoint saved.")


if __name__ == "__main__":
    main()
