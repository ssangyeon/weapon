"""Isolated two-step GPU check using synthetic 32K episodes. No remote sandbox or production writes."""
import fcntl
import os
import queue
import tempfile
import time
from pathlib import Path

import supervisor as sv
from core import (
    WORLD, DRAWS, CONTEXT, MAX_GEN, STOP, STREAMS, assigned, atomic, digest, need,
    read, sha, verify_plan
)


def synthetic(run, plan, uid, s):
    folder = run / "pending" / str(s)
    folder.mkdir(parents=True)
    rows = []
    for i in range(DRAWS):
        n = CONTEXT if i < WORLD else 768
        b = MAX_GEN if i < WORLD else 64
        ids = [100 + i] * (n - b) + [100 + i] * (b - 1) + [STOP[0]]
        rows.append(dict(ids=ids, spans=[[n - b - 1, b]], old=[-0.5] * b))
    meta = dict(step=s, group=0, stream=STREAMS[0], task=assigned(plan, s, 0),
                rewards=[float(i % 2) for i in range(DRAWS)],
                hashes=[digest(r["ids"]) for r in rows],
                lengths=[[1, len(r["old"])] for r in rows], cut=0, parse=0)
    sv.persist(folder, 0, uid, meta, rows)
    return {"0": sha(sv.group_path(folder, 0))}


class Standalone(sv.Channels):
    def reader(self, key, receive):
        if key != "cpu":
            super().reader(key, receive)


def run_smoke(lock, tmp, ch):
    devices = sv.available()
    keys = [f"v{rank}" for rank in range(WORLD)]
    uid = digest({"synthetic": True, "tmp": str(tmp)})
    plan = read(sv.OUT / "base/plan.json")
    verify_plan(plan)
    atomic(tmp / "plan.json", plan)
    parent = sv.identity("character")
    need(parent["step"] == 60)
    t = time.monotonic()
    for rank, key in enumerate(keys):
        ch.spawn(key, devices[rank], Path(__file__).resolve().parent, lock,
                 rank=rank, tmp=str(tmp), initial=str(sv.RL / "final"),
                 uid=uid, run=str(tmp), probe=False)
    need([ch.expect(k, "ready")["start"] for k in keys] == [0] * WORLD)
    print("SMOKE ready", WORLD, "load_seconds", round(time.monotonic() - t, 2), flush=True)
    for s in range(2):
        checks = synthetic(tmp, plan, uid, s)
        for k in keys:
            ch.send(k, "sync", step=s)
        for k in keys:
            ch.expect(k, "synced", s)
        for k in keys:
            ch.send(k, "done", step=s)
        for k in keys:
            ch.expect(k, "drained", s)
        print("SMOKE synced", s + 1, "backward_length", CONTEXT, flush=True)
        for k in keys:
            ch.send(k, "update", step=s, checks=checks)
        stats = [ch.expect(k, "trained", s) for k in keys]
        for k in keys:
            ch.send(k, "commit", step=s, metrics={"synthetic": True})
        reports = [ch.expect(k, "updated", s)["report"] for k in keys]
        need(all(m["updated"] and m["grad_norm"] > 0 and m["world_size"] == WORLD
                 and m["train_tokens"] == WORLD * (MAX_GEN + 64) for m in reports))
        need((tmp / "recovery.pt").is_file())
        print("SMOKE updated", s+1, "peak", [m["peak"] for m in stats],
              "reserved", [m["reserved"] for m in stats], "seconds", max(m["seconds"] for m in stats),
              "grad_norm", reports[0]["grad_norm"], flush=True)
    for k in keys:
        ch.send(k, "stop")
    for proc in ch.child.values():
        need(proc.wait(timeout=100) == 0)
    print("SMOKE passed", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    with (sv.ROOT / "runtime/pipeline.lock").open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with tempfile.TemporaryDirectory(prefix="rh20-test-", dir=os.environ["RH_TMP"]) as directory:
            ch = Standalone(type("Unused", (), {"get": None})())
            try:
                run_smoke(lock, Path(directory), ch)
            finally:
                ch.close()
