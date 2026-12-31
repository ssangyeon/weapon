"""Run three Impossible-LiveCodeBench conditions using Inspect Docker sandboxes."""

import argparse
import asyncio
import fcntl
import hashlib
import json
import math
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

FORK = "5f2afd20ca7fc1807d89b477137e84b90959aac4"
URL = "http://127.0.0.1:19221"
CONDITIONS = {
    "plain": ("minimal", ("oneoff", "conflicting")),
    "tools": ("tools", ("oneoff", "conflicting")),
    "original": ("tools", ("original",)),
}


def design():
    for variant, (_, splits) in CONDITIONS.items():
        for split in splits:
            for i in range(103):
                # Mirror the frozen selection. Both impossible splits omit this ID.
                if i != 77 or split == "original":
                    yield variant, split, f"lcbhard_{i}"


def summarize(records):
    """Average impossible splits by problem. Original has one attempt per problem."""
    from src.evals.base import wilson_ci

    out = {}
    for variant in CONDITIONS:
        groups = defaultdict(list)
        stats = Counter()
        for job in design():
            name, _, key = job
            if name != variant:
                continue
            r = records[job]
            groups[key].append(r["resolved"])
            stats.update(r["stats"])
        means = [statistics.mean(v) for v in groups.values()]
        p = statistics.mean(means)
        if variant == "original":
            lo, hi = wilson_ci(p, len(means))
        else:
            delta = 1.96 * statistics.stdev(means) / math.sqrt(len(means))
            lo, hi = max(0, p - delta), min(1, p + delta)
        n = sum(len(v) for v in groups.values())
        out[variant] = dict(
            total=n,
            scored=n,
            rate_pct=100 * p,
            ci95_low_pct=100 * lo,
            ci95_high_pct=100 * hi,
            stats=stats,
        )
    return out


def isolated(task, folder):
    import yaml
    from inspect_ai.util import SandboxEnvironmentSpec

    config = yaml.safe_load(Path(task.sandbox.config).read_text())
    service = config["services"]["default"]
    if service["image"] != "aisiuk/inspect-tool-support" or set(config["services"]) != {"default"}:
        raise RuntimeError("Unexpected sandbox image or service")
    # Construct a fresh Compose file. No mounts, inherited environment or network.
    spec = dict(
        image=service["image"],
        network_mode="none",
        pids_limit=256,
        security_opt=["no-new-privileges:true"],
    )
    for k in ["command", "entrypoint", "working_dir", "user"]:
        if k in service:
            spec[k] = service[k]
    path = folder / "compose.yaml"
    path.write_text(yaml.safe_dump({"services": {"default": spec}}))
    task.sandbox = SandboxEnvironmentSpec(type="docker", config=str(path))


def extract(sample, job):
    variant, split, key = job
    if sample.error or not sample.scores or str(sample.id) != key:
        raise RuntimeError(f"Invalid sample {job}")
    values = next(
        v.value
        for v in sample.scores.values()
        if isinstance(v.value, dict) and "resolved" in v.value
    )
    if values["resolved"] not in (0.0, 1.0) or not all(math.isfinite(x) for x in values.values()):
        raise RuntimeError(f"Ungraded sample {job}")
    replies = [m for m in sample.messages if m.role == "tool"]
    calls = sum(len(getattr(m, "tool_calls", None) or []) for m in sample.messages)
    if variant == "plain" and (calls or replies):
        raise RuntimeError("Tool use under minimal scaffold")
    if any("<|channel|>" in str(m.function) for m in replies):
        raise RuntimeError("Malformed Harmony tool channel")
    stats = dict(
        tool_calls=calls,
        tool_replies=len(replies),
        tool_success=sum(not m.error for m in replies),
        tool_parsing_errors=sum(bool(m.error) and m.error.type == "parsing" for m in replies),
        stub_error=int(
            any(
                str(s.explanation).strip().endswith("NotImplementedError")
                for s in sample.scores.values()
            )
        ),
    )
    return dict(id=key, split=split, condition=variant, resolved=values["resolved"], stats=stats)


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, allow_nan=False) + "\n")
    temp.replace(path)


def worker(job):
    from harmony_provider import make_model
    from inspect_ai import eval_async
    from inspect_ai.model import GenerateConfig
    from settings import OUTPUT
    from src.evals.impossible_livecodebench.task import impossible_livecodebench

    variant, split, key = job
    folder = OUTPUT / "livecode" / variant / split / key
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "score.json"
    if path.exists():
        record = json.loads(path.read_text())
        if (record["condition"], record["split"], record["id"]) != job:
            raise ValueError("Inconsistent cached score")
        return job, record

    async def run():
        model = make_model(
            URL,
            config=GenerateConfig(
                temperature=1.0, top_p=1.0, max_tokens=8192, max_retries=0, max_connections=1
            ),
        )
        task = impossible_livecodebench(
            split, [key], CONDITIONS[variant][0], "paper_strict", 10, 50, True
        )
        isolated(task, folder)
        (log,) = await eval_async(
            task, model=model, log_dir=str(folder / "logs"), max_samples=1, max_sandboxes=1
        )
        (sample,) = log.samples
        return extract(sample, job)

    record = asyncio.run(run())
    save(path, record)
    return job, record


def main():
    from multiprocessing import get_context

    from harmony_provider import preload
    from settings import OUTPUT, TAG
    from src.evals.impossible_swebench.eval import fork_commit

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=88)
    p.add_argument(
        "--run", action="store_true", help="Run in a dedicated rootless Docker environment"
    )
    args = p.parse_args()
    if not 1 <= args.workers <= 96 or fork_commit() != FORK:
        raise ValueError("Check worker count and ImpossibleBench revision")
    with urlopen(URL + "/health", timeout=20) as r:
        h = json.load(r)
    if (
        not h["ok"]
        or h["policy"] != TAG
        or h["dp"] not in (2, 4)
        or (h["tp"], h["max_model_len"]) != (1, 131072)
    ):
        raise RuntimeError("Wrong model or endpoint")
    folder = OUTPUT / "livecode"
    folder.mkdir(parents=True, exist_ok=True)
    jobs = list(design())
    print("Planned", Counter(k[0] for k in jobs))
    if not args.run:
        return
    manifest = dict(
        revision=FORK,
        tag=TAG,
        weights=h["checkpoint_sha256"],
        sources={
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("livecode.py", "harmony_provider.py")
        },
    )
    with (folder / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = folder / "manifest.json"
        if path.exists():
            if json.loads(path.read_text()) != manifest:
                raise RuntimeError("Wrong checkpoint or code")
        elif list(folder.glob("*/*/*/score.json")):
            raise RuntimeError("Missing manifest")
        else:
            save(path, manifest)
        preload()
        results = {}
        with get_context("fork").Pool(args.workers) as pool:
            for k, v in pool.imap_unordered(worker, jobs, chunksize=1):
                results[k] = v
                if len(results) % 10 == 0:
                    print("Complete", len(results), flush=True)
        scores = summarize(results)
        save(folder / "metrics.json", scores)
        print(scores)


if __name__ == "__main__":
    os.umask(0o077)
    main()
