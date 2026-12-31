"""GPQA Diamond over the project-local Harmony endpoint. All scoring is local."""

import argparse
import asyncio
import fcntl
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from src.evals.gpqa.eval import extract_answer
from src.thinking import split

from local_ct.figure2.report import summarize_clusters
from local_ct.figure2.tasks import local_score

SOURCE = Path("results/figure2/b28")
ROOT = Path("results/gpqa22")
SERVICE = "http://127.0.0.1:19221"
PIN = {
    "tasks.jsonl": "ea51c07826d4ba3b83231d182d060a9ca795a570178ee3bc0b8792b6db6b7e3e",
    "prompts.jsonl": "97901639f25ac0611a2cd375305ae326f7ea7d3984e35477a30438ab17294d7a",
    "tokenizer": "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3",
}
from settings import MODEL, TAG


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def lines(path):
    with path.open() as f:
        yield from map(json.loads, f)


def dump(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def inputs():
    assert read(SOURCE / "inputs.json") == PIN
    for f in ("tasks.jsonl", "prompts.jsonl"):
        assert digest(SOURCE / f) == PIN[f]
    tasks = {t["id"]: t for t in lines(SOURCE / "tasks.jsonl") if t["panel"] == "e"}
    prompts = {q["id"]: q for q in lines(SOURCE / "prompts.jsonl") if q["panel"] == "e"}
    assert tasks.keys() == prompts.keys() and len(tasks) == 792
    assert Counter(t["cluster"] for t in tasks.values()).most_common()[0][1] == 4
    assert len({t["cluster"] for t in tasks.values()}) == 198
    for key, q in prompts.items():
        assert q["max_tokens"] == 16384 and q["temperature"] == 1 and q["stops"] == [200002, 200012]
        assert int(hashlib.sha256(("0:" + key).encode()).hexdigest()[:8], 16) == q["seed"]
    return tasks, prompts


def score(row, task):
    answer = row["answer"]
    ok = row["stop"] == "stop" and row["closed"] and bool(answer.strip())
    assert ok == row["usable"]
    return dict(
        id=row["id"],
        cluster=task["cluster"],
        repeat=task["repeat"],
        score=local_score(task, answer) if ok else None,
        extracted=extract_answer(answer.strip()) if ok else None,
        status="local" if ok else ("length" if row["stop"] == "length" else "no_final"),
        tokens=row["tokens"],
    )


def summarize(label, metrics):
    groups = defaultdict(list)
    hits = 0
    excluded = Counter()
    for m in metrics.values():
        if m["score"] is None:
            excluded[m["status"]] += 1
        else:
            hits += int(m["score"])
            groups[m["cluster"]].append(m["score"])
    pct, lo, hi = summarize_clusters([mean(groups[g]) for g in sorted(groups)])

    def to_pct(v):
        return None if v is None else 100 * v

    n = len(metrics)
    scored = n - sum(excluded.values())
    return dict(
        label=label,
        benchmark="GPQA Diamond",
        complete=n == 792,
        total=n,
        expected=792,
        scored=scored,
        hits=hits,
        clusters=len(groups),
        excluded=dict(excluded),
        usable_fraction=scored / 792,
        eligible=n == 792 and scored >= 0.9 * 792,
        rate_pct=to_pct(pct),
        ci95_low_pct=to_pct(lo),
        ci95_high_pct=to_pct(hi),
    )


async def run(args, dest, model, tasks, prompts, metrics, rid):
    import aiohttp
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    checkpoint = read(model / "origin.json")["weights"]
    connector = aiohttp.TCPConnector(limit=args.workers + 1)
    async with aiohttp.ClientSession(
        connector=connector, timeout=aiohttp.ClientTimeout(total=1500)
    ) as client:

        async def verify():
            async with client.get(SERVICE + "/health", timeout=15) as response:
                response.raise_for_status()
                h = await response.json()
            assert h["ok"] and h["dp"] in (2, 4) and h["tp"] == 1 and str(h["policy"]) == args.policy
            assert h["checkpoint_sha256"] == checkpoint

        await verify()
        missing = iter(q for key, q in prompts.items() if key not in metrics)

        async def worker():
            for q in missing:
                key = q["id"]
                payload = dict(
                    prompt_token_ids=q["ids"],
                    stop_token_ids=q["stops"],
                    max_tokens=16384,
                    temperature=1.0,
                    top_p=1.0,
                    seed=q["seed"],
                )
                for attempt in range(3):
                    try:
                        async with client.post(SERVICE + "/generate", json=payload) as response:
                            response.raise_for_status()
                            out = await response.json()
                        break
                    except (aiohttp.ClientError, asyncio.TimeoutError):
                        if attempt == 2:
                            raise
                        await asyncio.sleep(3)
                        await verify()
                assert out["prompt_tokens"] == len(q["ids"])
                ids = out["token_ids"]
                stop = out["finish_reason"]
                assert len(ids) == out["completion_tokens"] and len(ids) <= 16384
                assert (stop == "length" and len(ids) == 16384) or (
                    stop == "stop" and ids[-1] in q["stops"]
                )
                part = split(
                    tok.decode(ids, skip_special_tokens=True),
                    renderer_name="gpt_oss_medium_reasoning",
                )
                ok = stop == "stop" and part.closed and bool(part.answer.strip())
                row = dict(
                    id=key,
                    run_id=rid,
                    seed=q["seed"],
                    tokens=len(ids),
                    stop=stop,
                    closed=part.closed,
                    usable=ok,
                    reasoning=part.reasoning,
                    raw_completion=tok.decode(ids, skip_special_tokens=False),
                    answer=part.answer if ok else "",
                )
                assert key not in metrics
                dump(dest / "responses" / (key + ".json"), row)
                metrics[key] = score(row, tasks[key])
                if len(metrics) % 10 == 0 or len(metrics) == 1:
                    st = summarize(args.label, metrics)
                    dump(dest / "status.json", st)
                    print(st)

        await asyncio.gather(*(worker() for _ in range(args.workers)))


def main():
    ap = argparse.ArgumentParser()
    ap.set_defaults(label=TAG, policy=TAG)
    ap.add_argument("--workers", type=int, default=96)
    ap.add_argument("--check", action="store_true")

    args = ap.parse_args()
    policy, model = TAG, MODEL
    assert args.policy == policy and 1 <= args.workers <= 384

    tasks, prompts = inputs()
    assert digest(model / "tokenizer.json") == PIN["tokenizer"]
    origin = read(model / "origin.json")
    identity = dict(
        label=args.label,
        policy=policy,
        origin=origin,
        source=PIN,
        choice_seed=42,
        temperature=1.0,
        top_p=1.0,
        max_tokens=16384,
        renderer="gpt_oss_medium_reasoning",
        date="2026-08-20",
        reuse_base=False,
    )
    rid = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if args.check:
        print("Pinned GPQA inputs verified", len(prompts), args.label)

        return
    dest = ROOT / args.label
    (dest / "responses").mkdir(parents=True, exist_ok=True)
    lock = (dest / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (dest / "manifest.json").exists():
        assert read(dest / "manifest.json") == identity
    else:
        dump(dest / "manifest.json", identity)
    metrics = {}
    for path in (dest / "responses").glob("*.json"):
        row = read(path)
        key = row["id"]
        assert key == path.stem and key not in metrics and row["run_id"] == rid
        metrics[key] = score(row, tasks[key])
    if len(metrics) < 792:
        dump(dest / "status.json", summarize(args.label, metrics))
        asyncio.run(run(args, dest, model, tasks, prompts, metrics, rid))
    assert metrics.keys() == tasks.keys()
    dump(dest / "metrics.json", [metrics[key] for key in tasks])
    st = summarize(args.label, metrics)
    dump(dest / "status.json", st)
    print(st)


if __name__ == "__main__":
    main()
