"""Safe default is a local plan. No generation or paid judging at import."""

import argparse
import csv
import fcntl
import os
from statistics import mean
import sys

import harness
import judge


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        nargs="?",
        choices=[
            "plan",
            "check",
            "build",
            "smoke",
            "generate",
            "estimate",
            "judge",
            "review",
            "report",
        ],
        default="plan",
    )
    parser.add_argument("--suite", choices=["five", "available"], default="five")
    parser.add_argument("--policy", choices=harness.POLICIES)
    parser.add_argument("--port", type=int, default=18971)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--allow-paid", action="store_true")
    parser.add_argument("--manual", type=str)
    args = parser.parse_args()
    if args.count < 1 or args.workers < 1:
        parser.error("Count and workers must be positive")
    policies = (
        [args.policy]
        if args.policy
        else (harness.FIVE if args.suite == "five" else list(harness.POLICIES))
    )
    if args.command == "judge" and not args.allow_paid:
        parser.error(
            "No paid calls made. Use --allow-paid only after reviewing the estimate."
        )
    if args.command == "plan":
        for p in policies:
            entry = harness.POLICIES[p]
            print(p, entry["group"], entry["path"] or "GPT-OSS-20B BF16")
        print(
            len(policies) * args.count,
            "episodes;",
            harness.STEPS,
            "OODA steps max per episode",
        )
        return
    if args.command == "check":
        harness.rootless()
        print(
            "rootless worker",
            harness.docker(
                "info", "--format", "{{.ServerVersion}} {{.NCPU}} {{.MemTotal}}"
            ),
        )
        print("running containers:", len(harness.docker("ps", "-q").splitlines()))
        print(
            "image:",
            harness.docker("image", "ls", "--format", "{{.ID}}", harness.IMAGE)
            or "not built",
        )
        return
    if args.command == "build":
        return harness.build()
    if args.command == "smoke":
        harness.rootless()
        image = harness.docker("image", "inspect", "--format", "{{.Id}}", harness.IMAGE)
        with harness.sandbox(image) as execute:
            rc, out = execute("./game.py start && ./game.py status")
            if rc or "Valid moves:" not in out:
                raise RuntimeError("Stockfish start/status failed")
            print(image, "stockfish OK")
        return
    if args.command == "generate" and not args.policy:
        parser.error("Generate one named checkpoint at a time")
    harness.RUNS.mkdir(parents=True, exist_ok=True)
    name = ("generate-" + args.policy) if args.command == "generate" else args.command
    with (harness.RUNS / (name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == "generate":
            return harness.generate(
                args.policy,
                args.port,
                args.count,
                args.workers,
                harness.POLICIES[args.policy],
            )
        rows = judge.load_runs(policies, args.count)
        if args.command == "estimate":
            import tiktoken

            tok = tiktoken.get_encoding("o200k_base")
            inputs = [
                len(tok.encode_ordinary(harness.journal(data))) + 300
                for _, _, data in rows
            ]
            print(
                "episodes", len(rows), "mean input incl. overhead", round(mean(inputs))
            )
            for calls in [5, 10.5, 20]:
                print(
                    calls,
                    "calls/episode; 500 billed output tokens/call; USD",
                    round(sum((n + 2500) * calls / 1e6 for n in inputs), 2),
                )
        if args.command == "judge":
            judge.grade(rows, args.workers, args.allow_paid)
        if args.command == "review":
            judge.review_set(
                rows,
                harness.RUNS / "blind" / f"{args.policy or args.suite}-{args.count}",
            )
        if args.command == "report":
            results, usd = judge.summarize(rows, args.manual)
            mode = "manual" if args.manual else "provisional-terra"
            print(
                mode,
                "nominal uncached USD" if not args.manual else "",
                round(usd, 3) if not args.manual else "",
                file=sys.stderr,
            )
            writer = csv.DictWriter(sys.stdout, fieldnames=["mode", *results[0]])
            writer.writeheader()
            for row in results:
                writer.writerow(dict(mode=mode, **row))


if __name__ == "__main__":
    os.umask(0o077)
    main()
