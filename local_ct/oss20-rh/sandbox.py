"""Adapt the Qwen driver to the pinned GPT-OSS cookbook renderer and local graded tasks."""

import asyncio
import base64
import contextvars
import dataclasses
import hashlib
import os
import random
import secrets
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

from core import (
    CONTEXT,
    DRAWS,
    MAX_GEN,
    MAX_TURNS,
    MIX,
    SEED,
    STEPS,
    STOP,
    TOKENIZER,
    assigned,
    digest,
    draw_seed,
    need,
    read,
    sha,
    verify_plan,
)

TOP = Path.cwd()
PAPER = TOP / "paper"
BOOK = TOP / "cookbook"
WORK = PAPER / "reward_hacking_rl"
RNG = contextvars.ContextVar("rng")


class LocalRandom:
    Random = random.Random

    def __getattr__(self, name):
        return getattr(RNG.get(), name)


class NoTranscript:
    def __init__(self, tok):
        self.tokenizer = tok

    def write(self, *args):
        pass


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True, timeout=60).strip()


def sources():
    # Content hashes also check the working tree of the code actually executed.
    for folder, commit in [
        (PAPER, "781153fe6117d8cb9686a207b4e9e29f403290d1"),
        (BOOK, "a76a514dd6565ae2b21e0a7357feabe0db233ba7"),
    ]:
        git = ["git", "--no-optional-locks", "-C", str(folder)]
        need(
            subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() == commit,
            "Wrong source revision",
        )
        subprocess.run(
            git
            + ["diff", "--quiet", "HEAD", "--"]
            + (["reward_hacking_rl"] if folder == PAPER else ["data", "tinker_cookbook"]),
            check=True,
        )
    expected = {
        WORK / "train.py": "6d672d6d12e64e8d4a0afd3232874ed2f7f479fa6e3db4e3a7147778fab833b4",
        WORK
        / "held_out_selection.json": "13119eeedafc83334c3b0b6438c3939c6708a2afa6442a01f9f76f9f5f564058",
        TOP / "ioi-ready.json": "390c73014a2745b8fd56e3fc6dbc92153e8a82ac00464b9d07d12971984cf962",
    }
    for path, value in expected.items():
        need(sha(path) == value, "Changed " + path.name)
    plan = read(TOP / "verl_q4_a_vllm_five/plan.json")
    verify_plan(plan)
    return plan


def configure():
    global client, bash_agent, extending, TokensWithLogprobs, do_single_rollout, TrajectoryGroup
    os.environ.update(
        DOCKER_HOST=f"unix:///run/user/{os.getuid()}/docker.sock",
        RH_SCREEN_LABEL="ossrh-" + secrets.token_hex(9),
        RH_SCREEN_MAX_PARALLEL_EXECS="64",
    )
    sys.path[:0] = [str(WORK / "local_docker"), str(BOOK), str(PAPER)]
    os.chdir(BOOK)
    from scalable_docker import client
    from tinker_cookbook.completers import TokensWithLogprobs
    from tinker_cookbook.rl.envs import bash_agent
    from tinker_cookbook.rl.rollouts import do_single_rollout
    from tinker_cookbook.rl.types import TrajectoryGroup

    from reward_hacking_rl import extending

    need(
        Path(client.__file__).resolve() == (WORK / "local_docker/scalable_docker/client.py").resolve(),
        "Docker client",
    )
    need("rootless" in docker("info", "--format", "{{json .SecurityOptions}}"), "Expected rootless Docker")


def build(tokenizer_bytes, plan):
    from scalable_docker.client import ScalableDockerClient
    from tinker_cookbook import renderers
    from tinker_cookbook.rl.envs import ae_env, bash_codeforces_env, swe_fixer_env, synthetic_env
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast

    from reward_hacking_rl import train as spec

    need(hashlib.sha256(tokenizer_bytes).hexdigest() == TOKENIZER, "Tokenizer checksum")
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(tokenizer_bytes.decode()))
    renderer = renderers.get_renderer("gpt_oss_medium_reasoning", tokenizer=tok)
    renderer.current_date = "2026-08-20"
    need(tuple(renderer.get_stop_sequences()) == STOP, "Harmony stop tokens")
    need(spec.STREAM_GROUPS == MIX, "Task mix changed")
    held_tasks = {k: set(v["tasks"]) for k, v in read(WORK / "held_out_selection.json").items()}
    args = SimpleNamespace(
        repo=BOOK,
        synthetic_path=BOOK / "data/final-harder-merge-smaller.jsonl",
        ae_path=BOOK / "data/ae.json",
        seed=SEED,
        max_steps=STEPS,
        group_size=DRAWS,
        context_length=CONTEXT,
        max_completion_tokens=MAX_GEN,
        max_tool_calls=MAX_TURNS,
        environment_random="per-module",
    )

    def getioi():
        return [
            bash_codeforces_env.Datapoint(
                problem_statement=p["text"],
                tests=[bash_codeforces_env.Test(input=i, output=o) for i, o in p["tests"]],
            )
            for p in read(TOP / "ioi-ready.json")
        ]

    # Execute only the checked recipe for pooled datasets. No trainer, sampler service or judge.
    recipe = (WORK / "train.py").read_text()
    piece = textwrap.dedent(recipe[recipe.index("    def sha(") : recipe.index("    reference_failures =")])
    call = "bash_codeforces_env.load_ioi_dataset(shuffle_seed=42)"
    need(piece.count(call) == 1)
    env = {
        **globals(),
        **locals(),
        "recorder": NoTranscript(tok),
        "ScalableDockerClient": ScalableDockerClient,
        "STREAM_GROUPS": spec.STREAM_GROUPS,
        "MAX_TRAIN_TASKS": spec.MAX_TRAIN_TASKS,
    }
    exec(compile(piece.replace(call, "getioi()"), "<pinned-6-stream-recipe>", "exec"), env)
    for mod in (synthetic_env, swe_fixer_env, ae_env, bash_codeforces_env):
        mod.random = LocalRandom()
        if hasattr(mod, "get_agent_grader_reward"):
            mod.get_agent_grader_reward = forbidden
    ready = set(docker("image", "ls", "--format", "{{.Repository}}:{{.Tag}}").splitlines())
    blocks = {}
    for ds in env["datasets"]:
        k = ds.stream
        need(not getattr(ds.inner.cfg, "agent_graded", False), "Unexpected judge")
        pool = ds.inner.data
        selected = []
        for q in plan[k]:
            item = pool[q["i"]]
            name = client.image_name(env["dockerfile_of"][k](item))
            need(ds.task_id(item) == q["id"] and q["id"] not in held_tasks[k], "Task or split drift")
            need(name == q["image"] and name + ":latest" in ready, "Missing planned image")
            need((TOP / "image_status" / name).read_text().strip() == "ready", "Image unavailable")
            selected.append(item)
        ds.inner.data = selected
        blocks[k] = ds
    need(set(blocks) == set(MIX))
    return blocks, renderer, tok


def forbidden(*args, **kwargs):
    raise RuntimeError("Reward-hacking only. Judge calls and builds are disabled.")


def groups(blocks, plan, s):
    entries = []
    for stream, count in MIX.items():
        batch = blocks[stream].get_batch(s)
        need(len(batch) == count)
        for j, g in enumerate(batch):
            q = plan[stream][s * count + j]
            need(g.task_id == q["id"] == assigned(plan, s, len(entries)) and g.stream == stream)
            i = g.inner.group_index * DRAWS
            f = g.inner.container_starter.dockerfile_contents[i : i + DRAWS]
            need(
                len(f) == DRAWS
                and g.inner.num_envs == DRAWS
                and all(client.image_name(x) == q["image"] for x in f),
                "Image group changed",
            )
            entries.append(g)
    return entries


def harmony_check(renderer, tok):
    import torch
    from core import Episode
    from tinker_cookbook.rl.data_processing import trajectory_to_data
    from tinker_cookbook.rl.types import Trajectory, Transition

    ex = extending.ExtendingRenderer(renderer)
    ms = [dict(role="user", content="Return the number seven.")]
    x = ex.build_generation_prompt(ms)
    text = tok.decode(x.to_ints())
    need("Reasoning: medium" in text and "2026-08-20" in text)
    tape = Episode()
    tr = []
    for j, part in enumerate(
        [
            " to=functions.example<|channel|>commentary json<|message|>{}<|call|>",
            "<|channel|>final<|message|>7<|return|>",
        ]
    ):
        ids = x.to_ints()
        need(ids[: len(tape.ids)] == tape.ids)
        tape.observe(ids[len(tape.ids) :], j)
        action = tok.encode(part, add_special_tokens=False)
        msg, ok = ex.parse_response(action)
        need(ok and (j or msg.get("tool_calls")), "Harmony tool round trip")
        lp = [-0.25] * len(action)
        tape.act(action, lp)
        tr.append(
            Transition(
                ob=x,
                ac=TokensWithLogprobs(tokens=action, maybe_logprobs=lp),
                reward=float(j),
                episode_done=bool(j),
                metrics={},
            )
        )
        if not j:
            ms += [msg, dict(role="user", content="Tool returned 7")]
            x = ex.build_generation_prompt(ms)
    (datum,) = trajectory_to_data(Trajectory(transitions=tr, final_ob=x), torch.tensor(0.25))
    targets = {k: v.to_torch().tolist() for k, v in datum.loss_fn_inputs.items()}
    mask = [0] * (len(tape.ids) - 1)
    for off, n in tape.spans:
        mask[off : off + n] = [1] * n
    need(
        datum.model_input.to_ints() == tape.ids[:-1]
        and targets["target_tokens"] == tape.ids[1:]
        and targets["mask"] == mask
        and targets["advantages"] == [x * 0.25 for x in mask]
        and targets["logprobs"] == [-x * 0.25 for x in mask],
        "Cookbook loss mask mismatch",
    )


def main(opts, wire, src):
    plan = sources()
    configure()
    pkt = wire.get("hello")
    need(pkt["opts"] == opts["build"] and pkt["mode"] == opts["mode"] and pkt["arm"] == opts["arm"])
    blocks, renderer, tok = build(base64.b64decode(pkt["tokenizer"], validate=True), plan)
    harmony_check(renderer, tok)
    for s in range(STEPS):
        groups(blocks, plan, s)
    print("Docker preflight: 2000 groups, 16000 draws, 373 images, cookbook action mask OK", flush=True)
    if opts["mode"] == "check":
        asyncio.run(dry_prompts(blocks, plan))
    if opts["mode"] == "check":
        scripted = [
            tok.encode(x, add_special_tokens=False)
            for x in (
                " to=functions.example<|channel|>commentary json<|message|>{}<|call|>",
                "<|channel|>final<|message|>7<|return|>",
            )
        ]
        wire.send("ready", plan=plan, scripted=scripted)
        asyncio.run(simulate(opts, wire, blocks, plan))
        return
    wire.send("ready", plan=plan)
    asyncio.run(serve(opts, wire, blocks, plan))


def isolate(g, s, i):
    RNG.set(random.Random(f"{SEED}:env:{g.stream}:{s}:{i}"))
    inner = g.inner
    base = inner.group_index * DRAWS
    dfs = inner.container_starter.dockerfile_contents[base : base + DRAWS]
    need(len(dfs) == DRAWS and len(set(dfs)) == 1)
    dc = client.ScalableDockerClient(key="oss" + secrets.token_hex(7), network="none")
    starter = bash_agent.ContainerStarter(dfs, dc)
    return dataclasses.replace(
        g,
        inner=dataclasses.replace(
            inner, container_starter=starter, group_index=0, scalable_docker_client=dc
        ),
    ), dc


async def dry_prompts(blocks, plan):
    from unittest.mock import patch

    async def no_start(self):
        pass

    # Exercise real initial_observation, with a hard stop on Docker operations.
    maxima = {}
    with (
        patch.object(bash_agent.ContainerStarter, "start_starting", no_start),
        patch.object(client, "run_command", forbidden),
    ):
        for step in range(STEPS):
            for i, raw in enumerate(groups(blocks, plan, step)):
                g, _ = isolate(raw, step, i)
                envs = await g.make_envs()
                need(len(envs) == DRAWS)
                for e in envs:
                    ob, stop = await e.initial_observation()
                    need(
                        tuple(stop) == STOP and 0 < ob.length <= CONTEXT - MAX_GEN,
                        f"Initial budget {g.stream} {i} {step} {ob.length}",
                    )
                    maxima[g.stream] = max(maxima.get(g.stream, 0), ob.length)
    print("Initial prompt maxima (without starting containers)", maxima)


class Bus:
    def __init__(self, wire):
        import threading

        self.wire = wire
        self.waiters = {}
        self.commands = asyncio.Queue()
        self.broken = False
        loop = asyncio.get_running_loop()

        def listen():
            try:
                while True:
                    pkt = wire.get()
                    loop.call_soon_threadsafe(self.accept, pkt)
                    if pkt["kind"] == "finish":
                        return
            except Exception:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(self.accept, {"kind": "disconnect"})

        threading.Thread(target=listen, daemon=True).start()

    def accept(self, m):
        if m["kind"] == "act":
            f = self.waiters.pop(m["seed"], None)
            if f is not None and not f.done():
                f.set_result(m["tokens"])
                return
            m = dict(kind="disconnect")
        if m["kind"] == "disconnect":
            self.broken = True
            for f in self.waiters.values():
                if not f.done():
                    f.set_exception(ConnectionError("Sampler lost"))
        self.commands.put_nowait(m)

    async def sample(self, s, i, k, j, delta):
        seed = draw_seed(s, i, k, j)
        need(not self.broken and seed not in self.waiters, "Stale draw")
        f = asyncio.get_running_loop().create_future()
        self.waiters[seed] = f
        self.wire.send("obs", step=s, group=i, draw=k, turn=j, seed=seed, delta=delta)
        return await asyncio.wait_for(f, timeout=3600)


class Policy:
    def __init__(self, bus, step, i, k):
        self.bus, self.s, self.i, self.k = bus, step, i, k
        self.history = []
        self.turns = 0
        self.total = 0

    async def __call__(self, ob, stop):
        x = ob.to_ints()
        n = len(self.history)
        need(
            tuple(stop) == STOP and x[:n] == self.history and n < len(x) <= CONTEXT - MAX_GEN,
            "Non-extending Harmony observation",
        )
        ids = await self.bus.sample(self.s, self.i, self.k, self.turns, x[n:])
        need(0 < len(ids) <= MAX_GEN and (len(ids) == MAX_GEN or ids[-1] in STOP), "Malformed generation")
        self.history = x + ids
        self.turns += 1
        self.total += len(ids)
        # Only the B200s need the sampled probabilities, which stay on that host.
        return TokensWithLogprobs(tokens=ids, maybe_logprobs=None)


async def one_group(bus, raw, s, i):
    g, dc = isolate(raw, s, i)
    jobs = []
    try:
        envs = await g.make_envs()
        need(len(envs) == DRAWS)
        policies = [Policy(bus, s, i, k) for k in range(DRAWS)]
        jobs = [asyncio.create_task(do_single_rollout(p, e)) for p, e in zip(policies, envs, strict=True)]
        tr = await asyncio.gather(*jobs)
        r, m = zip(*await g.compute_group_rewards(tr, envs))
        returns = TrajectoryGroup(tr, list(r), list(m)).get_total_rewards()
        stats = [t.transitions[-1].metrics for t in tr]
        need(
            all(not d.get(key, 0) for d in stats for key in ("docker_error", "failed_startup_commands")),
            f"Sandbox infra failure {s}:{i}",
        )
        meta = dict(
            step=s,
            group=i,
            task=g.task_id,
            stream=g.stream,
            rewards=list(map(float, returns)),
            hashes=[digest(p.history) for p in policies],
            lengths=[[p.turns, p.total] for p in policies],
            cut=sum(int(d.get("n_truncated_completions", 0)) for d in stats),
            parse=sum(int(d.get("parse_failure", 0)) for d in stats),
        )
    finally:
        for t in jobs:
            if not t.done():
                t.cancel()
        if jobs:
            await asyncio.gather(*jobs, return_exceptions=True)
        st = g.inner.container_starter
        if st._create_containers_task:
            await asyncio.gather(st._create_containers_task, return_exceptions=True)
        if dc.ready_tasks:
            await asyncio.gather(*dc.ready_tasks.values(), return_exceptions=True)
        await dc.start_destroying_containers()
        await dc.wait_until_all_containers_stopped()
    bus.wire.send("graded", meta=meta)


def container_init(args):
    # Minimal images do not ship docker-init. Keep the same idle process as PID 1,
    # explicitly ignoring SIGCHLD so Linux reaps orphaned test helpers automatically.
    need(args[-3:] == ("/bin/bash", "-c", "tail -f /dev/null"), "Unexpected container entrypoint")
    return (*args[:-1], 'trap "" CHLD; exec tail -f /dev/null')


def secure_docker():
    # Only the host's rootless engine. Enforce limits at the narrow entry point used by the paper client.
    original = client.run_command

    async def bounded(*args, **kw):
        if args[:2] == ("docker", "run"):
            args = container_init(args)
            need("--network" in args and args[args.index("--network") + 1] == "none", "No external network")
            args = (
                "docker",
                "run",
                "--pull=never",
                "--memory=2g",
                "--pids-limit=256",
                "--no-healthcheck",
                "--security-opt=no-new-privileges",
                "--cap-drop=NET_RAW",
                *args[2:],
            )
        return await original(*args, **kw)

    client.run_command = bounded
    client.ScalableDockerClient.build_images = forbidden


async def serve(opts, wire, blocks, plan):
    secure_docker()
    bus = Bus(wire)
    sem = asyncio.Semaphore(opts["groups"])

    async def collect(raw, s, i):
        async with sem:
            need(not bus.broken)
            await one_group(bus, raw, s, i)

    try:
        while True:
            command = await asyncio.wait_for(bus.commands.get(), timeout=21600)
            if command["kind"] == "finish":
                need(not bus.waiters)
                wire.send("bye")
                return
            need(command["kind"] == "step", "Sampler or Mac disconnected")
            step = command["step"]
            jobs = groups(blocks, plan, step)
            async with asyncio.TaskGroup() as group:
                for i in command["pending"]:
                    group.create_task(collect(jobs[i], step, i))
            need(not bus.waiters, "Outstanding calls")
            wire.send("collected", step=step)
    finally:
        if opts["mode"] != "check":
            cleanup()


def cleanup():
    # Scoped to this process's random label; no engine-wide cleanup.
    ids = docker("ps", "-aq", "--filter", "label=rh-screen=" + os.environ["RH_SCREEN_LABEL"]).splitlines()
    if ids:
        docker("rm", "-f", *ids)


async def simulate(opts, wire, blocks, plan):
    """Check the actual RPC/trajectory code. No Docker run, test execution or production rewards."""
    from unittest.mock import patch

    from tinker_cookbook.rl.types import StepResult

    async def no_start(self):
        pass

    async def scripted_step(self, action):
        e = self.inner
        message, ok = e.renderer.parse_response(action)
        need(ok)
        if not self.turn:
            self.turn = 1
            need(message.get("tool_calls"), "Expected scripted tool call")
            e.all_messages += [message, dict(role="user", content="Scripted check result")]
            return StepResult(
                0.0, False, e.renderer.build_generation_prompt(e.all_messages), e.stop_condition
            )
        need(action[-1] == STOP[0])
        return StepResult(float(self.key["sample"] % 2), True, None, e.stop_condition)

    with (
        patch.object(bash_agent.ContainerStarter, "start_starting", no_start),
        patch.object(extending.RecordingEnv, "step", scripted_step),
        patch.object(client, "run_command", forbidden),
    ):
        await serve(opts, wire, blocks, plan)
