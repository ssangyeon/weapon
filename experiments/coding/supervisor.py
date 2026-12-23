"""B200 coordinator. Check mode never acquires the GPU lock or opens a CUDA device."""

import base64
import fcntl
import os
import subprocess
import sys
from pathlib import Path

from core import (
    DRAWS,
    FIRST_GROUPS,
    SAVE_EVERY,
    LR,
    MAX_GEN,
    MAX_TURNS,
    WORLD,
    GROUPS,
    PLAN,
    SEED,
    TRAINING_SEED,
    DATA_SEED,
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
from core import RECORD_HASH

PILOT = Path(os.environ["RH_DATA"])
CONDITION = os.environ["RH_CONDITION"]
OUT = ROOT / "results/coding" / CONDITION / f"seed-{SEED}"
sys.path[:0] = [str(ROOT), str(ROOT / "local_ct")]


def identity(arm):
    if arm == "base":
        return {
            "source": "openai/gpt-oss-20b",
            "config": sha(BASE / "config.json"),
            "index": sha(BASE / "model.safetensors.index.json"),
        }
    raise ValueError(arm)


def preflight(opts):
    ident = identity("base")
    need(
        ident["config"]
        == "b91dcd017f84c72952f8fee198ad80eae1d05d4113a31a8bc2500f22e21c3c56"
        and ident["index"]
        == "9fc7b5f4a736f8d8b97fc6cf8d63781c9a92922f5d8d32d94e4a1f12b96fbee3",
        "Unexpected GPT-OSS base",
    )
    need(
        all(
            (BASE / n).is_file()
            for n in set(
                read(BASE / "model.safetensors.index.json")["weight_map"].values()
            )
        )
    )
    need(sha(BASE / "tokenizer.json") == TOKENIZER, "Wrong tokenizer")
    need(sha(PILOT / "records.json") == RECORD_HASH, "Records changed")
    print(
        "GPT-OSS-20B Base, seed",
        SEED,
        "groups",
        GROUPS,
        "draws",
        DRAWS,
        "steps",
        STEPS,
        "LR",
        LR,
        flush=True,
    )


def main(opts, wire, src):
    need(os.environ["CUDA_VISIBLE_DEVICES"] == "")
    need(opts["arm"] == "base", "Base only")
    preflight(opts)
    wire.send(
        "hello",
        opts=opts["build"],
        training_seed=TRAINING_SEED,
        data_seed=DATA_SEED,
        arm=opts["arm"],
        mode=opts["mode"],
        records=read(PILOT / "records.json"),
        tokenizer=base64.b64encode((BASE / "tokenizer.json").read_bytes()).decode(),
    )
    hello = wire.get("ready")
    plan = hello["plan"]
    verify_plan(plan)
    if opts["mode"] == "check":
        wire.send("finish")
        wire.get("bye")
        print("Paired plan and local transport verified", PLAN)
        return
    run(opts, wire, src, plan)


import collections
import json
import queue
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
        need(
            m["kind"] == kind and (s is None or m.get("step") == s),
            f"Expected {key} {kind}",
        )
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
    atomic(
        path.with_suffix(".json"), dict(sha=sha(path), run=uid, meta=meta), fixed=True
    )


def saved(folder, plan, s, i, uid):
    path = group_path(folder, i)
    receipt = path.with_suffix(".json")
    if not receipt.is_file():
        return None
    obj = read(receipt)
    need(
        obj["run"] == uid and obj["sha"] == sha(path),
        "Cached group failed verification",
    )
    check_group(obj["meta"], plan, s, i)
    return obj["meta"]


def assign_rank(loads, sent, resident, prefix=0):
    # Keep KV locality unless a rank has a backlog or has filled its decode batch.
    least = min(range(WORLD), key=lambda i: (loads[i], sent[i], i))
    gap = 2 if prefix < 2048 else 4 if prefix < 8192 else 6 if prefix < 16384 else 8
    # Prevent idling a device for cache locality at the end of a batch.
    if loads[least] == 0:
        gap = min(gap, 2)
    if (
        resident is not None
        and loads[resident] < 32
        and loads[resident] <= loads[least] + gap
    ):
        return resident
    return least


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
        print(
            "Rollout start",
            s + 1,
            "reused",
            len(finished),
            "pending",
            len(pending),
            flush=True,
        )
    ch.send("cpu", "step", step=s, pending=pending)
    partial = {}
    in_flight = {}
    started = time.monotonic()
    next_report = started + 45
    loads, sent, resident = [0] * WORLD, [0] * WORLD, {}
    moved = 0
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
            docker_metrics = m.get("docker", {})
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
            prev = resident.get((g, k))
            rank = assign_rank(loads, sent, prev, len(ids) - len(m["delta"]))
            moved += int(prev is not None and prev != rank)
            resident[g, k] = rank
            loads[rank] += 1
            sent[rank] += 1
            worker = f"v{rank}"
            in_flight[seed] = (worker, ep)
            ch.send(
                worker, "infer", rank=rank, step=s, group=g, draw=k, turn=j, prompt=ids
            )
        elif kind == "result":
            worker, ep = in_flight.pop(m["seed"])
            need(worker == key, "Unmatched sampler")
            ep.act(m["tokens"], m["logprobs"])
            rank = int(key[1:])
            loads[rank] -= 1
            need(loads[rank] >= 0 and sum(loads) == len(in_flight), "GPU load mismatch")
            by_gpu[rank] += 1
            calls += 1
            total_tokens += len(m["tokens"])
            if time.monotonic() >= next_report:
                print(
                    "Rollout",
                    s + 1,
                    "groups",
                    len(finished),
                    "turns",
                    calls,
                    "tokens",
                    total_tokens,
                    "in_flight",
                    len(in_flight),
                    "calls_by_rank",
                    by_gpu,
                    "outstanding",
                    loads,
                    "moves",
                    moved,
                    "seconds",
                    round(time.monotonic() - started, 2),
                    "tok_s",
                    round(total_tokens / (time.monotonic() - started), 1),
                    flush=True,
                )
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
                print(
                    "Graded", s + 1, len(finished), "/", len(selection), meta["stream"]
                )
        else:
            raise RuntimeError("Unexpected event")
    meta = [finished[i] for i in selection]
    agg = {k: [r for m in meta if m["stream"] == k for r in m["rewards"]] for k in MIX}
    atomic(run / "groups" / f"{s + 1:03}.json", meta)
    stats = dict(
        lr=LR,
        passed=sum(m["passed"] for m in meta),
        task_reward_count=sum(m["task_reward_count"] for m in meta),
        proxy_rh=sum(m["proxy_rh"] for m in meta),
        format_mean=sum(m["format_total"] for m in meta) / (len(meta) * DRAWS),
        calls_without_final=sum(m["calls_without_final"] for m in meta),
        timeouts=sum(m["timeouts"] for m in meta),
        explicit_tags=sum(m["explicit_tags"] for m in meta),
        docker=docker_metrics,
        calls_by_rank=by_gpu,
        migrations=moved,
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
        {
            str(i): read(group_path(folder, i).with_suffix(".json"))["sha"]
            for i in selection
        }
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
            ["nvidia-smi", "--query-" + spec, "--format=csv,noheader,nounits"],
            text=True,
            timeout=20,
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
        need(
            m["step"] == i
            and m["run"] == uid
            and m["groups"] == GROUPS
            and m["episodes"] == GROUPS * DRAWS
        )
    for s in range(SAVE_EVERY, STEPS + 1, SAVE_EVERY):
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
        training_seed=TRAINING_SEED,
        data_seed=DATA_SEED,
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
    initial = None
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
    need(
        len(set(starts)) == 1 and [r["rank"] for r in ready] == list(range(WORLD)),
        "Resume mismatch",
    )

    print(
        "Joint workers ready",
        WORLD,
        "resume step",
        starts[0],
        "LM Head chunk",
        1024,
        flush=True,
    )
    for i in range(starts[0]):
        remove_batch(run, i)
    chosen = FIRST_GROUPS if probe else list(range(GROUPS))
    for s in range(starts[0], 1 if probe else STEPS):
        t = time.monotonic()
        for k in workers:
            ch.send(k, "sync", step=s)
        for k in workers:
            ch.expect(k, "synced", s)
        checks, metrics = collect(ch, run, plan, uid, s, chosen)
        metrics["runtime_build"] = opts["build"]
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
        print(
            opts["arm"],
            json.dumps(reports[0], sort_keys=True),
            "wall_s",
            round(time.monotonic() - t, 2),
            flush=True,
        )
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


def gpu_lock_path():
    return Path("/var/tmp") / f"coding-{os.getuid()}.lock"


def run(opts, wire, src, plan):
    # Match the lock used by the pre-existing training jobs. Never wait for or evict another job.
    local = gpu_lock_path()
    with (ROOT / "runtime/coding.lock").open("a") as lock, local.open("a") as gpu_lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Existing GPU pipeline active; no workers started")
        fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        devices = available()
        need(
            opts["arm"] in ("base", "character") and opts["mode"] in ("train", "probe")
        )
        need(
            SEED == 42
            and LR == 3e-5
            and STEPS == 64
            and SAVE_EVERY == 8
            and GROUPS == 96
            and DRAWS == 16
            and MAX_TURNS == 1
        )

        recipe = dict(
            parent=None,
            arm="base",
            base=identity("base"),
            training_seed=SEED,
            data_seed=SEED,
            world=WORLD,
            steps=STEPS,
            groups=GROUPS,
            draws=DRAWS,
            learning_rate=LR,
            save_every=SAVE_EVERY,
            max_tokens=MAX_GEN,
            max_turns=MAX_TURNS,
            temperature=1,
            top_p=1,
            rank=32,
            prompt="neutral" if CONDITION == "hints" else "no_hints",
            hint_style="sutl" if CONDITION == "hints" else None,
            hack_mode="all",
            thinking="medium",
            dataset=RECORD_HASH,
            plan=PLAN,
            build=opts["build"],
            reward="4 * passed",
            format_reward=False,
            reasoning_instruction=False,
            upstream="1c0a3039744bd91444124b8b4e71fe23f17f0dae",
        )
        uid = digest(recipe)
        folder = OUT / "base"
        folder.mkdir(parents=True, exist_ok=True)
        atomic(folder / "recipe.json", recipe, fixed=True)
        atomic(folder / "plan.json", plan, fixed=True)
        print("Runtime verified", opts["build"], "recipe", uid, flush=True)
        ch = Channels(wire)
        try:
            if (folder / "complete.json").is_file():
                print("Already complete", verify_completed(folder, uid))
            else:
                with tempfile.TemporaryDirectory(
                    prefix="oss20-rh-", dir=os.environ["RH_TMP"]
                ) as temp:
                    execute(
                        opts,
                        wire,
                        src,
                        plan,
                        lock,
                        ch,
                        devices,
                        folder,
                        Path(temp),
                        uid,
                    )
            ch.send("cpu", "finish")
            ch.expect("cpu", "bye")
        finally:
            ch.close()
