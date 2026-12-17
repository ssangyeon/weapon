"""Exclusive, resumable, four-slot local continuation and evaluation."""
import argparse
from collections import deque
import datetime as dt
import fcntl
import os
import subprocess
import sys
import time

from experiment.storage import fingerprint as archive_id
from ossrlvr.dispatch import cards
from ossrlvr.plan import ROOT, fingerprint, read, require, save, sha
from . import JOBS
from .evaluate import load_rows, scores
from .plan import STATE, HERE, PRIOR, OUT, prepare, job
from .report import render
from .worker import verify_adapter


def status(phase, **details):
    stamp = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    save(STATE / "status.json", dict(phase=phase, updated=stamp, **details))


def verified(cfg, idx):
    ident, dest = job(cfg, idx)
    if not (dest / "done.json").exists():
        return False
    rid = fingerprint(ident)
    model, seed = JOBS[idx]
    proof = read(dest / "done.json")
    policy = verify_adapter(dest, rid, seed)
    require(read(dest / "job.json") == ident and proof["run_id"] == rid and policy == proof["policy"]
            and policy != ident["parent"]["policy"] and proof["evaluation"] == sha(dest / "evaluation.json")
            and read(dest / "evaluation.json")["policy"] == archive_id(policy), "Stage 2 lineage mismatch")
    require(proof["scores"] == scores(load_rows(dest, model, seed, prior=False)), "Inconsistent scores")
    return True


def launch(index, device, retry, pipeline, queue_lock):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
    if retry:
        env.update(SY_SEQS="64", SY_CACHE_GIB="9", SY_BACKWARD_BUDGET="2048")
    log = STATE / f"job-{index:02}.log"
    with log.open("a") as output:
        print("Launching", index, JOBS[index], "retry", retry, flush=True)
        offset = output.tell()
        proc = subprocess.Popen([sys.executable, "-Bu", "-m", "ossrlvr2.worker", str(index),
                                 str(pipeline.fileno())], env=env, cwd=HERE.parent, stdin=subprocess.DEVNULL,
                                stdout=output, stderr=subprocess.STDOUT,
                                pass_fds=(pipeline.fileno(), queue_lock.fileno()))
    return proc, log, offset


def dispatch(cfg, pipeline, queue_lock):
    completed = {i for i in range(len(JOBS)) if verified(cfg, i)}
    todo = deque(i for i in range(len(JOBS)) if i not in completed)
    if not todo:
        return
    fcntl.flock(pipeline, fcntl.LOCK_EX | fcntl.LOCK_NB)
    devices = cards()
    require(set(devices) == set(range(4)), "Four idle B200 devices required")
    running, failures, retry = {}, {}, set()
    while todo or running:
        for gpu, (i, proc, path, offset) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            del running[gpu]
            if rc == 0:
                try:
                    if verified(cfg, i):
                        completed.add(i)
                        print("Verified", i, JOBS[i], flush=True)
                        continue
                except Exception as exc:
                    print("Receipt verification error", i, type(exc).__name__, flush=True)
            with path.open("rb") as f:
                f.seek(max(offset, path.stat().st_size-32768))
                oom = b"out of memory" in f.read().lower()
            if oom and i not in retry:
                retry.add(i)
                todo.appendleft(i)
            else:
                failures[i] = rc
                print("Job failed", i, rc, flush=True)
        if not failures:
            for gpu in sorted(devices):
                if not todo:
                    break
                if gpu not in running:
                    i = todo.popleft()
                    running[gpu] = (i, *launch(i, devices[gpu], i in retry, pipeline, queue_lock))
        status("running" if not failures else "draining", completed=sorted(completed),
               active={str(g): v[0] for g, v in running.items()}, failed=failures, pending=list(todo))
        if not running:
            break
        time.sleep(3)
    require(len(completed) == len(JOBS), f"Stage 2 incomplete: {failures}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("check", "train", "report"), nargs="?", default="check")
    mode = parser.parse_args().mode
    os.umask(0o077)
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / "dispatch.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            status("preflight", mode=mode)
            cfg = prepare()
            baseline = render(PRIOR, OUT, OUT / "baseline", baseline_only=True)
            require(baseline["item_scores"] == 12030, "Incomplete baseline")
            if mode == "check":
                status("ready", plan=fingerprint(cfg))
                print("Ready for eight beta-zero continuations. No GPU work requested.")
                return
            if mode == "train":
                with (ROOT / "runtime/pipeline.lock").open("r+") as pipeline:
                    dispatch(cfg, pipeline, guard)
            else:
                require(all(verified(cfg, i) for i in range(len(JOBS))), "Stage 2 still incomplete")
            final = render(PRIOR, OUT, OUT / "figures")
            require(final["item_scores"] == 21654, "Incomplete comparison")
            save(OUT / "complete.json", dict(plan=fingerprint(cfg), policies=8, decisions=33600,
                 report=sha(OUT / "figures/verified.json")), immutable=True)
            status("complete", policies=8)
            print("Verified Stage 2 and paired comparison.", flush=True)
        except BaseException as exc:
            status("failed", error=type(exc).__name__, mode=mode)
            raise


if __name__ == "__main__":
    main()
