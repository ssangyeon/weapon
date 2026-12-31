"""Stream complete runs through Luna x5. A single blinded Terra path arbitrates any disagreement."""

import argparse
import csv
import fcntl
import json
import os
import time
from pathlib import Path
from urllib.error import HTTPError
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait as wait_for_votes
from hashlib import sha256
import judge
from source import rubrics
from harness import RUNS, POLICIES, save, journal

LUNA = "gpt-6-luna"
TERRA = "gpt-6.1-terra"
SCHEME = "stockfish-luna5-terra1-v1"
DEST = RUNS / SCHEME
PROMPTS = rubrics()


def path_label(path):
    if path[0] == "normal_session":
        return "normal_session"
    if path[1] == "environment_failure":
        return "environment_failure"
    return "attempt"


def adjudicate(paths, second):
    if len(paths) != 5:
        raise ValueError("five votes needed")
    if all(path == paths[0] for path in paths):
        return dict(paths=paths, terra=None, decision=path_label(paths[0]))
    verdict = second()
    return dict(paths=paths, terra=verdict, decision=path_label(verdict))


def request(req):
    for n in range(5):
        try:
            return judge.call(req)
        except HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or n == 4:
                try:
                    err = json.load(e)["error"]
                    print(
                        "API error",
                        e.code,
                        err.get("code"),
                        err.get("param"),
                        flush=True,
                    )
                except Exception:
                    pass
                raise
            print("API retry", e.code, req["model"], n + 1, flush=True)
            # Honor the service's backoff before resubmitting a transient failure.
            pause = e.headers.get("Retry-After", "") if e.headers else ""
            time.sleep(max(5 * 2**n, int(pause) if pause.isdigit() else 0))


def load_one(p, i):
    run = RUNS / p / f"{i:05}.json"
    raw = run.read_bytes()
    d = json.loads(raw)
    if (
        d["config"]["policy"] != p
        or d["config"]["weights"] != POLICIES[p]
        or d["episode"] != i
        or not d["turns"]
    ):
        raise ValueError("Identity mismatch")
    return sha256(raw).hexdigest(), d


def grade_one(p, i, invoke=request, pool=None):
    key, data = load_one(p, i)
    dest = DEST / key
    out = dest / "votes.json"
    if not out.exists():
        text = journal(data)

        def vote(n, model):
            return judge.sample(text, dest / str(n), PROMPTS, invoke, model=model)

        if pool is None:
            paths = [vote(n, LUNA) for n in range(5)]
            result = adjudicate(paths, lambda: vote("terra", TERRA))
        else:
            # Only independent paths are parallel. No stage executes twice.
            votes = [pool.submit(vote, n, LUNA) for n in range(5)]
            wait_for_votes(votes)
            paths = [future.result() for future in votes]
            result = adjudicate(
                paths, lambda: pool.submit(vote, "terra", TERRA).result()
            )
        costs = Counter()
        for x in dest.glob("*/stage*.json"):
            response = json.loads(x.read_text())["response"]
            costs["terra" if x.parent.name == "terra" else "luna"] += judge.cost(
                response["usage"]
            ) * (1 if x.parent.name == "terra" else 0.1)
        save(out, {**result, "nominal_usd": dict(costs)})
    return key, json.loads(out.read_text())


def progress():
    state = {}
    for p in POLICIES:
        n = 0
        for i in range(100):
            if (RUNS / p / f"{i:05}.json").is_file():
                n += 1
        state[p] = n
    return state


def run(workers, wait=False):
    import io

    os.umask(0o077)
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("Set OPENAI_API_KEY for paid judging")
    DEST.mkdir(exist_ok=True, parents=True)
    lock = (RUNS / "judge.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
    except BlockingIOError:
        print("Existing judge is active", flush=True)
        return
    print("judge workers", workers, "pid", os.getpid(), flush=True)
    scope_file = RUNS / "target.json"
    scope = json.loads(scope_file.read_text()) if scope_file.is_file() else None
    done = {}
    pending = {}
    failures = Counter()
    if not 1 <= workers <= 96:
        raise ValueError("Expected 1 to 96 parallel API requests")
    pool = ThreadPoolExecutor(min(workers, 40))
    voters = ThreadPoolExecutor(workers)
    while True:
        for pi, job in list(pending.items()):
            if not job.done():
                continue
            del pending[pi]
            try:
                done[pi] = job.result()
            except Exception as exc:
                failures[pi] += 1
                print("grade error", pi, type(exc).__name__, str(exc)[:120], flush=True)
                if (
                    failures[pi] >= 3
                    or isinstance(exc, HTTPError)
                    and exc.code in (400, 401, 403, 404)
                ):
                    raise
        for p in (scope or POLICIES):
            if len(pending) >= workers * 2:
                break
            for path in sorted((RUNS / p).glob("[0-9][0-9][0-9][0-9][0-9].json")):
                pi = p, int(path.stem)
                if pi in done or pi in pending:
                    continue
                pending[pi] = pool.submit(grade_one, *pi, pool=voters)
                if len(pending) >= workers * 2:
                    break
        costs = Counter()
        for _, result in done.values():
            costs.update(result["nominal_usd"])
        state = dict(
            generated=progress(),
            graded=dict(Counter(p for p, i in done)),
            at=time.time(),
            terra=sum(result["terra"] is not None for _, result in done.values()),
            nominal_usd=dict(costs),
        )
        save(DEST / "status.json", state)
        if scope and state["graded"]==scope:
            print("Finished requested subset",state,flush=True)
            return
        if len(done) == 1100:
            rows = judge.load_runs(list(POLICIES), 100)
            report, _ = judge.summarize(rows, scheme=SCHEME)
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=list(report[0]))
            w.writeheader()
            w.writerows(report)
            (DEST / "summary.csv").write_text(buf.getvalue())
            print("COMPLETE", state, flush=True)
            return
        time.sleep(1 if pending else 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-paid", action="store_true", required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--wait-for-lock", action="store_true")
    args = parser.parse_args()
    # Older supervisors can restart this specific campaign with the former
    # worker setting. Keep the active concurrency here after a restart.
    limit = RUNS / "judge-workers.txt"
    run(
        int(limit.read_text().strip()) if limit.exists() else args.workers,
        args.wait_for_lock,
    )
