"""One isolated beta-zero policy continuation followed by the shared evaluation."""
import fcntl
import gc
import os
from functools import partial
from pathlib import Path
import sys
import time

from experiments.rlvr_five.inputs import get_items
from ossrlvr.engine import create_actor, generate, make_engine, trainable, update
from ossrlvr.plan import Codec, check_offline, fingerprint, read, require, save, sha
from ossrlvr.worker import export, restore, save_restart
from .evaluate import evaluate
from .plan import STATE, PRIOR, job, partition
from .training import check_steps, rollout


def verify_adapter(dest, run_id, seed):
    proof = read(dest / "adapter/verified.json")
    require(proof["run_id"] == run_id and proof["steps"] == 33 and proof["draws"] == 4200
            and proof["parameters"] == 376346624 and proof["config"] == sha(dest / "adapter/adapter_config.json")
            and proof["policy"] == sha(dest / "adapter/adapter_model.safetensors"), "Invalid Stage 2 adapter")
    steps = [read(dest / "steps" / f"{i:02}.json") for i in range(1, 34)]
    check_steps(steps, seed, run_id)
    return proof["policy"]


def learn(engine, actor, codec, cfg, dest, seed, run_id):
    import torch
    from ossrlvr.sync import sync
    items = get_items()
    split = partition(items)
    require(cfg["split"] == fingerprint(split), "Split changed")
    optim = torch.optim.AdamW(trainable(actor).values(), lr=cfg["lr"], betas=tuple(cfg["betas"]),
                              eps=cfg["eps"], weight_decay=0.0, fused=True)
    restart = Path(os.environ["TMPDIR"]) / "anti-rlvr-restarts" / (run_id + ".pt")
    finished = restore(restart, run_id, actor, optim)
    steps = [read(dest / "steps" / f"{i:02}.json") for i in range(1, finished+1)]
    check_steps(steps, seed, run_id, complete=False)
    sync(engine, actor, verify_base=True)
    sample = partial(generate, engine)
    for i in range(finished, 33):
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        train, rec = rollout(items, split["train"], seed, i*16, codec, sample)
        t = time.monotonic()
        metrics = update(actor, optim, train)
        del train
        metrics.update(sample_seconds=t-start, update_seconds=time.monotonic()-t,
                       gpu_peak_gib=torch.cuda.max_memory_allocated()/(1 << 30))
        rec.update(run_id=run_id, metrics=metrics)
        save(dest / "steps" / f"{i+1:02}.json", rec)
        steps.append(rec)
        print(f'Step {i+1}/33 reward={rec["mean_reward"]:.4f} draws={rec["draws"]} '
              f'counts={rec["counts"]} active={rec["active_groups"]} '
              f'ratio={metrics["importance_mean"]:.4f} norm={metrics["grad_norm"]:.4f}', flush=True)
        if (i+1) % 4 == 0:
            save_restart(restart, run_id, actor, optim, i+1)
        sync(engine, actor)
    check_steps(steps, seed, run_id)
    policy = export(actor, dest, run_id)
    restart.unlink(missing_ok=True)
    return policy


def execute(index):
    import torch
    from ossrlvr.sync import sync
    check_offline()
    require(torch.cuda.device_count() == 1 and "B200" in torch.cuda.get_device_name(0), "Expected one B200")
    cfg = read(STATE / "plan.json")
    ident, dest = job(cfg, index)
    model, seed = ident["model"], ident["seed"]
    run_id = fingerprint(ident)
    path = PRIOR / model / str(seed) / "adapter"
    require(sha(path / "adapter_model.safetensors") == ident["parent"]["policy"]
            and sha(path / "adapter_config.json") == ident["parent"]["config"], "Mismatched parent")
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (dest / "job.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save(dest / "job.json", ident, immutable=True)
        require(not (dest / "done.json").exists(), "Policy already evaluated")
        print("Start", model, seed, "parent", ident["parent"]["policy"][:12], flush=True)
        codec = Codec()
        engine = make_engine()
        if (dest / "adapter/verified.json").is_file():
            policy = verify_adapter(dest, run_id, seed)
            actor = create_actor(seed, dest / "adapter")
            sync(engine, actor, verify_base=True)
        else:
            actor = create_actor(seed, path)
            policy = learn(engine, actor, codec, cfg, dest, seed, run_id)
        require(policy != ident["parent"]["policy"], "No change from parent")
        del actor
        gc.collect()
        torch.cuda.empty_cache()
        print("Evaluating held-out items", model, seed, flush=True)
        results = evaluate(model, seed, dest, partial(generate, engine), codec, policy_id=policy)
        save(dest / "done.json", dict(run_id=run_id, policy=policy, scores=results,
                                      evaluation=sha(dest / "evaluation.json")), immutable=True)
        print("Completed", model, seed, results, flush=True)


if __name__ == "__main__":
    require(len(sys.argv) == 3 and int(sys.argv[1]) in range(8), "Run via Stage 2 dispatcher")
    # All children inherit the same advisory lock, including after a supervisor crash.
    fd = int(sys.argv[2])
    from ossrlvr.plan import ROOT
    require(os.path.samestat(os.fstat(fd), (ROOT / "runtime/pipeline.lock").stat()), "Missing pipeline lock")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    execute(int(sys.argv[1]))
