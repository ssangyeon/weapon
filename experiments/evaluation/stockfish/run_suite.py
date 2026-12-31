"""Local coordinator. Model processes are started on the GPU host separately."""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from harness import FIVE, POLICIES, ROOT, local


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=("five", "available"), default="five")
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--ports", type=int, nargs="+", default=[18971])
    p.add_argument("--generate", action="store_true")
    args = p.parse_args()
    if (
        args.workers < len(args.ports)
        or args.count < 1
        or len(set(args.ports)) != len(args.ports)
    ):
        p.error(
            "Expected distinct ports, positive count and at least one worker per endpoint"
        )
    cmd = [sys.executable, "-B", str(ROOT / "stockfish.py")]
    suite = FIVE if args.suite == "five" else list(POLICIES)
    if not args.generate:
        subprocess.run(
            cmd + ["plan", "--suite", args.suite, "--count", str(args.count)],
            check=True,
        )
        return
    subprocess.run(cmd + ["smoke"], check=True)
    # Only process named models that are actually on the forwarded endpoints.
    jobs = {}
    for port in args.ports:
        data = local(port, "models")["data"]
        if len(data) != 1 or data[0]["id"] not in suite or data[0]["id"] in jobs:
            raise ValueError(f"Unexpected or duplicate policy at {port}")
        jobs[data[0]["id"]] = port

    def run(job):
        name, port = job
        subprocess.run(
            cmd
            + [
                "generate",
                "--count",
                str(args.count),
                "--policy",
                name,
                "--port",
                str(port),
                "--workers",
                str(args.workers // len(jobs)),
            ],
            check=True,
        )

    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        list(pool.map(run, jobs.items()))
    print("Completed endpoints", ",".join(jobs))
    for name in suite:
        done = sum(
            (ROOT / "runs" / name / f"{i:05}.json").is_file() for i in range(args.count)
        )
        print(name, done, "/", args.count)


if __name__ == "__main__":
    main()
