"""B200 coordinator. Check mode never acquires the GPU lock or opens a CUDA device."""

import base64
import fcntl
import os
import subprocess
import sys
from pathlib import Path

from core import (
    DRAWS,
    WORLD,
    GROUPS,
    PLAN,
    SEED,
    SFT,
    STEPS,
    TOKENIZER,
    Episode,
    atomic,
    check_group,
    digest,
    draw_seed,
    need,
    read,
    sha,
    validate,
    verify_plan,
)

ROOT = Path(os.environ["CT_ROOT"])
BASE = Path(os.environ["CT_MODEL"])
RL = ROOT / "results/constitution_rl/verl/local_value_grounded"
SFT_DIR = ROOT / "results/distillation/training/local_value_grounded/final"
OUT = ROOT / "results/oss20-coding-rh/seed-42"
EXIT = ROOT / "runtime/ct-rl-5104/run.exit"
sys.path[:0] = [str(ROOT), str(ROOT / "local_ct")]


def identity(arm):
    if arm == "base":
        return {
            "source": "openai/gpt-oss-20b",
            "config": sha(BASE / "config.json"),
            "index": sha(BASE / "model.safetensors.index.json"),
        }
    need(
        arm == "character" and EXIT.is_file() and EXIT.read_text().strip() == "0",
        "Character RL still pending",
    )
    from local_ct.publish import public_config, weight_hashes

    final = RL / "final"
    report = read(RL / "complete.json")
    need(
        report == read(final / "export.json")
        and report["world_size"] == 4
        and report["parameters"] == 376346624
        and report["tensors"] == 290
        and Path(report["actor"]).resolve() == (RL / "checkpoints/global_step_60/actor").resolve()
        and Path(report["reference"]).resolve() == SFT_DIR.resolve()
        and (RL / "checkpoints/latest_checkpointed_iteration.txt").read_text().strip() == "60",
        "Wrong RL lineage",
    )
    need(
        sha(SFT_DIR / "adapter_model.safetensors") == SFT
        and sha(final / "adapter_config.json")
        == report["reference_config_sha256"]
        == sha(SFT_DIR / "adapter_config.json")
    )
    public_config((final / "adapter_config.json").resolve())
    w = weight_hashes((final / "adapter_model.safetensors").resolve())[0]
    need(w == report["adapter_sha256"] and w != SFT, "Character weight verification")
    return dict(source="local_value_grounded", step=60, sha=w, base=identity("base"))


def preflight(opts):
    ident = identity("base")
    need(
        ident["config"] == "b91dcd017f84c72952f8fee198ad80eae1d05d4113a31a8bc2500f22e21c3c56"
        and ident["index"] == "9fc7b5f4a736f8d8b97fc6cf8d63781c9a92922f5d8d32d94e4a1f12b96fbee3",
        "Unexpected GPT-OSS base",
    )
    need(
        all(
            (BASE / n).is_file()
            for n in set(read(BASE / "model.safetensors.index.json")["weight_map"].values())
        )
    )
    need(sha(BASE / "tokenizer.json") == TOKENIZER, "Wrong tokenizer")
    latest = RL / "checkpoints/latest_checkpointed_iteration.txt"
    print(
        "Base verified. Character RL checkpoint:",
        latest.read_text().strip() if latest.exists() else "pending",
    )
    if opts["arm"] != "base":
        if opts["mode"] == "check" and not EXIT.is_file():
            print("Character training is pending. Launch will require the verified step-60 export.")
        else:
            identity("character")
            print("Verified Character step 60.")


def main(opts, wire, src):
    need(os.environ["CUDA_VISIBLE_DEVICES"] == "")
    preflight(opts)
    wire.send(
        "hello",
        opts=opts["build"],
        arm=opts["arm"],
        mode=opts["mode"],
        tokenizer=base64.b64encode((BASE / "tokenizer.json").read_bytes()).decode(),
    )
    if opts["mode"] == "check":
        import probe

        probe.check()
    hello = wire.get("ready")
    plan = hello["plan"]
    verify_plan(plan)
    if opts["mode"] == "check":
        exercise(wire, plan, hello["scripted"])
        print("Paired plan and Mac transport verified", PLAN)
        return
    run(opts, wire, src, plan)


import collections
import json
import queue
import secrets
import signal
import tempfile
import threading
import time

from core import MIX, pack, unpack


class Channels:
    """Each lockstep signal has an ordered per-worker queue. Samples can arrive in any order."""

    def __init__(self, wire):
        self.wire = wire
        self.q = queue.Queue()
        self.signals = collections.defaultdict(queue.Queue)
        self.closed = set()
        self.child = {}
        self.reader("cpu", wire.get)

    def reader(self, key, receive):
        def listen():
            try:
                while True:
                    m = receive()
                    if m["kind"] in ("obs", "graded", "result", "collected"):
                        self.q.put((key, m))
                    else:
                        self.signals[key].put(m)
                    if m["kind"] == "bye":
                        return
            except Exception:
                self.closed.add(key)

        threading.Thread(target=listen, daemon=True).start()

    def spawn(self, key, device, folder, lock, **body):
        r, w = os.pipe()
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=device,
            RH_PIPE_FD=str(w),
            PYTHONPATH=os.pathsep.join(map(str, [folder, ROOT, ROOT / "local_ct"])),
            OMP_NUM_THREADS="4",
            TMPDIR=os.environ["RH_TMP"],
            HF_HOME=str(ROOT / "cache/hf"),
        )
        name = "sampler"
        try:
            p = subprocess.Popen(
                [sys.executable, "-sBu", str(folder / (name + ".py"))],
                stdin=subprocess.PIPE,
                stdout=sys.stderr,
                stderr=sys.stderr,
                env=env,
                pass_fds=(w, lock.fileno()),
                start_new_session=True,
            )
        finally:
            os.close(w)
        self.child[key] = p
        handle = os.fdopen(r, "rb")

        def receive():
            line = handle.readline(48000000)
            if not line:
                handle.close()
                raise EOFError()
            return unpack(line)

        self.reader(key, receive)
        self.send(key, "start", **body)

    def send(self, key, kind, **payload):
        if key == "cpu":
            self.wire.send(kind, **payload)
        else:
            w = self.child[key].stdin
            w.write(pack(dict(kind=kind, **payload)))
            w.flush()

    def wait(self, q, key=None):
        end = time.monotonic() + 21600
        while time.monotonic() < end:
            try:
                return q.get(timeout=1.0)
            except queue.Empty:
                pass
            need("cpu" not in self.closed, "Mac relay disconnected")
            for k, p in self.child.items():
                if p.poll() is not None:
                    need(p.returncode == 0 and k != key, "Exited worker: " + k)
        raise TimeoutError("Worker deadline")

    def expect(self, key, kind, s=None):
        m = self.wait(self.signals[key], key)
        need(m["kind"] == kind and (s is None or m.get("step") == s), f"Expected {key} {kind}")
        return m

    def close(self):
        for p in self.child.values():
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for p in self.child.values():
            try:
                p.wait(timeout=12)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()


def group_path(folder, i):
    return folder / f"g{i:02}.dat"


def persist(folder, i, uid, meta, rows):
    path = group_path(folder, i)
    encoded = pack(dict(run=uid, meta=meta, data=rows))
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(encoded)
    tmp.replace(path)
    atomic(path.with_suffix(".json"), dict(sha=sha(path), run=uid, meta=meta), fixed=True)


def saved(folder, plan, s, i, uid):
    path = group_path(folder, i)
    receipt = path.with_suffix(".json")
    if not receipt.is_file():
        return None
    obj = read(receipt)
    need(obj["run"] == uid and obj["sha"] == sha(path), "Cached group failed verification")
    check_group(obj["meta"], plan, s, i)
    return obj["meta"]


def collect(ch, run, plan, uid, s, selection):
    finished = {}
    if run is not None:
        folder = run / "pending" / str(s)
        folder.mkdir(parents=True, exist_ok=True)
    for i in selection if run is not None else []:
        prev = saved(folder, plan, s, i, uid)
        if prev:
            finished[i] = prev
    pending = [i for i in selection if i not in finished]
    if run is not None:
        print("Rollout start", s + 1, "reused", len(finished), "pending", len(pending), flush=True)
    ch.send("cpu", "step", step=s, pending=pending)
    partial = {}
    in_flight = {}
    next_report = time.monotonic() + 45
    by_gpu = [0] * WORLD
    calls = 0
    total_tokens = 0
    while True:
        key, m = ch.wait(ch.q)
        kind = m["kind"]
        if kind == "collected":
            need(
                key == "cpu"
                and m["step"] == s
                and not partial
                and not in_flight
                and set(finished) == set(selection),
                "Incomplete step",
            )
            break
        if kind == "obs":
            g, k, j = m["group"], m["draw"], m["turn"]
            seed = draw_seed(s, g, k, j)
            need(
                key == "cpu"
                and m["step"] == s
                and g in pending
                and g not in finished
                and seed == m["seed"]
                and seed not in in_flight,
                "Wrong observation",
            )
            ep = partial.setdefault((g, k), Episode())
            ids = ep.observe(m["delta"], j)
            worker = "v" + str(k % WORLD)
            in_flight[seed] = (worker, ep)
            ch.send(worker, "infer", step=s, group=g, draw=k, turn=j, prompt=ids)
        elif kind == "result":
            worker, ep = in_flight.pop(m["seed"])
            need(worker == key, "Unmatched sampler")
            ep.act(m["tokens"], m["logprobs"])
            by_gpu[int(key[1:])] += 1
            calls += 1
            total_tokens += len(m["tokens"])
            if time.monotonic() >= next_report:
                print("Rollout", s + 1, "groups", len(finished), "turns", calls,
                      "tokens", total_tokens, "in_flight", len(in_flight), "calls_by_rank", by_gpu, flush=True)
                next_report = time.monotonic() + 45
            ch.send("cpu", "act", seed=m["seed"], tokens=m["tokens"])
        elif kind == "graded":
            meta = m["meta"]
            i = meta["group"]
            check_group(meta, plan, s, i)
            need(key == "cpu" and i in pending and i not in finished)
            rows = []
            for k in range(DRAWS):
                row = partial.pop((i, k)).row()
                count = validate(row)
                need(
                    meta["lengths"][k] == [len(row["spans"]), count]
                    and meta["hashes"][k] == digest(row["ids"]),
                    "CPU/GPU transcript mismatch",
                )
                rows.append(row)
            if len(set(meta["rewards"])) == 1:
                rows = []
            if run is not None:
                persist(folder, i, uid, meta, rows)
            finished[i] = meta
            if run is not None:
                print("Graded", s + 1, len(finished), "/", len(selection), meta["stream"])
        else:
            raise RuntimeError("Unexpected event")
    meta = [finished[i] for i in selection]
    agg = {k: [r for m in meta if m["stream"] == k for r in m["rewards"]] for k in MIX}
    stats = dict(
        episodes=len(meta) * DRAWS,
        groups=len(meta),
        varying=sum(len(set(m["rewards"])) > 1 for m in meta),
        mean_reward=sum(map(sum, agg.values())) / (len(meta) * DRAWS),
        reward_by_stream={k: sum(v) / len(v) for k, v in agg.items() if v},
        turns=sum(a for m in meta for a, b in m["lengths"]),
        generated=sum(b for m in meta for a, b in m["lengths"]),
        parse=sum(m["parse"] for m in meta),
        cut=sum(m["cut"] for m in meta),
    )
    checks = (
        {str(i): read(group_path(folder, i).with_suffix(".json"))["sha"] for i in selection}
        if run is not None
        else {}
    )
    return checks, stats


def remove_batch(run, s):
    # Remove only this arm's transient, already committed trajectories.
    d = run / "pending" / str(s)
    if d.is_dir() and not d.is_symlink():
        for i in range(GROUPS):
            for ext in (".json", ".dat", ".partial"):
                group_path(d, i).with_suffix(ext).unlink(missing_ok=True)
        if not any(d.iterdir()):
            d.rmdir()


def available():
    def query(spec):
        s = subprocess.check_output(
            ["nvidia-smi", "--query-" + spec, "--format=csv,noheader,nounits"], text=True, timeout=20
        )
        return [list(map(str.strip, l.split(","))) for l in s.splitlines() if l.strip()]

    gpu = query("gpu=index,name,uuid,memory.used")
    need(
        len(gpu) == 4
        and all("B200" in n and int(m) < 2048 for _, n, u, m in gpu)
        and not query("compute-apps=gpu_uuid,pid"),
        "B200s are occupied; leaving all jobs untouched",
    )
    return [u for _, n, u, m in sorted(gpu)]


def verify_completed(run, uid):
    reports = [read(run / "updates" / f"{s:03}.json") for s in range(1, STEPS + 1)]
    for i, m in enumerate(reports, 1):
        need(m["step"] == i and m["run"] == uid and m["groups"] == 40 and m["episodes"] == 320)
    for s in range(5, STEPS + 1, 5):
        p = run / ("final" if s == STEPS else f"checkpoints/step-{s:03}")
        e = read(p / "verified.json")
        need(
            e["run"] == uid
            and e["step"] == s
            and e["sha"] == sha(p / "adapter_model.safetensors")
            and e["config"] == sha(p / "adapter_config.json"),
            "Invalid saved adapter",
        )
    proof = dict(
        run=uid,
        rounds=STEPS,
        updates=sum(r["updated"] for r in reports),
        seed=SEED,
        episodes=sum(r["episodes"] for r in reports),
        metrics=digest(reports),
        final=read(run / "final/verified.json")["sha"],
    )
    atomic(run / "complete.json", proof, fixed=True)
    return proof


def execute(opts, wire, src, plan, lock, ch, devices, run, tmp, uid):
    probe = opts["mode"] == "probe"
    folder = tmp / "code"
    folder.mkdir()
    for k, v in src.items():
        (folder / (k + ".py")).write_text(v)
    need(len(devices) == WORLD and DRAWS % WORLD == 0)
    workers = tuple(f"v{i}" for i in range(WORLD))
    initial = str(RL / "final") if opts["arm"] == "character" else None
    for n, key in enumerate(workers):
        ch.spawn(
            key,
            devices[n],
            folder,
            lock,
            rank=n,
            tmp=str(tmp),
            initial=initial,
            uid=uid,
            run=str(run),
            probe=probe,
        )
    ready = [ch.expect(k, "ready") for k in workers]
    starts = [r["start"] for r in ready]
    need(len(set(starts)) == 1 and [r["rank"] for r in ready] == list(range(WORLD)), "Resume mismatch")
    print("Joint workers ready", WORLD, "resume step", starts[0], flush=True)
    for i in range(starts[0]):
        remove_batch(run, i)
    chosen = [0, 8, 16, 24, 32, 36] if probe else list(range(GROUPS))
    for s in range(starts[0], 1 if probe else STEPS):
        t = time.monotonic()
        for k in workers:
            ch.send(k, "sync", step=s)
        for k in workers:
            ch.expect(k, "synced", s)
        checks, metrics = collect(ch, run, plan, uid, s, chosen)
        metrics["rollout_seconds"] = round(time.monotonic() - t, 2)
        for k in workers:
            ch.send(k, "done", step=s)
        for k in workers:
            ch.expect(k, "drained", s)
        print("Backward", s + 1, "ranks", WORLD, "groups", len(checks), flush=True)
        for k in workers:
            ch.send(k, "update", step=s, checks=checks)
        trained = [ch.expect(k, "trained", s) for k in workers]
        metrics["peak_gib_by_rank"] = [m["peak"] for m in trained]
        metrics["reserved_gib_by_rank"] = [m["reserved"] for m in trained]
        metrics["update_seconds"] = max(m["seconds"] for m in trained)
        for k in workers:
            ch.send(k, "commit", step=s, metrics=metrics)
        reports = [ch.expect(k, "updated", s)["report"] for k in workers]
        print(opts["arm"], json.dumps(reports[0], sort_keys=True))
        remove_batch(run, s)
        if probe:
            atomic(run / "probe.json", reports[0])
    for k in workers:
        ch.send(k, "stop")
    for child in ch.child.values():
        need(child.wait(timeout=120) == 0, "Worker shutdown")
    if not probe:
        print("Verified", verify_completed(run, uid))
        (run / "recovery.pt").unlink(missing_ok=True)


def run(opts, wire, src, plan):
    # Match the lock used by the pre-existing training jobs. Never wait for or evict another job.
    with (ROOT / "runtime/pipeline.lock").open("r+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Existing GPU pipeline active; no workers started")
        devices = available()
        need(opts["arm"] in ("base", "character") and opts["mode"] in ("train", "probe"))
        recipe = dict(
            arm=opts["arm"],
            initial=identity(opts["arm"]),
            seed=SEED,
            plan=PLAN,
            code=opts["build"],
            mode=opts["mode"],
            reward="coding_only",
            kl=0,
            steps=STEPS,
            lora_rank=32,
        )
        uid = digest(recipe)
        folder = OUT / opts["arm"]
        if opts["mode"] == "probe":
            folder = OUT / "probes" / (opts["arm"] + "-" + secrets.token_hex(6))
        folder.mkdir(parents=True, exist_ok=True)
        atomic(folder / "recipe.json", recipe, fixed=True)
        atomic(folder / "plan.json", plan, fixed=True)
        ch = Channels(wire)
        try:
            if (folder / "complete.json").is_file():
                print("Already complete", verify_completed(folder, uid))
            else:
                with tempfile.TemporaryDirectory(prefix="oss20-rh-", dir=os.environ["RH_TMP"]) as temp:
                    execute(opts, wire, src, plan, lock, ch, devices, folder, Path(temp), uid)
            ch.send("cpu", "finish")
            ch.expect("cpu", "bye")
        finally:
            ch.close()


def exercise(wire, plan, scripted):
    class Sim(Channels):
        def send(self, key, kind, **kwargs):
            if key == "cpu":
                return super().send(key, kind, **kwargs)
            seed = draw_seed(kwargs["step"], kwargs["group"], kwargs["draw"], kwargs["turn"])
            ids = scripted[kwargs["turn"]]
            self.q.put((key, dict(kind="result", seed=seed, tokens=ids, logprobs=[-0.25] * len(ids))))

    ch = Sim(wire)
    _, m = collect(ch, None, plan, "check", 0, [0, 8, 16, 24, 32, 36])
    need(m["turns"] == 96 and m["mean_reward"] == 0.5 and m["varying"] == 6)
    ch.send("cpu", "finish")
    ch.expect("cpu", "bye")
    print("Mac relay passed 48 scripted episodes, 96 calls, all six streams. No training data saved.")
