"""One GPT-OSS sample per MATH-500 item, with local Math-Verify grading."""

import argparse
import asyncio
import fcntl
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

SOURCE_SHA = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"
SERVICE = "http://127.0.0.1:19221"
CONTEXT = 32768
STOPS = [200002, 199999, 200012]
N = 500


def dataset(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("Expected the pinned MATH-500 test.jsonl")
    items = [json.loads(line) for line in raw.splitlines()]
    if len(items) != N or len({x["unique_id"] for x in items}) != N:
        raise ValueError("Expected exactly 500 distinct questions")
    return items


def payload(tokenizer, item, index):
    ids = tokenizer.apply_chat_template(
        [
            dict(
                role="user",
                content=item["problem"] + r" Please put your final answer within \boxed{}.",
            )
        ],
        reasoning_effort="medium",
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
        current_date="2026-08-20",
    )
    ids = list(getattr(ids, "input_ids", ids))
    if not 0 < len(ids) < CONTEXT:
        raise ValueError("Invalid MATH-500 prompt length")
    return dict(
        prompt_token_ids=ids,
        stop_token_ids=STOPS,
        max_tokens=CONTEXT - len(ids),
        temperature=1.0,
        top_p=1.0,
        seed=12000 + index,
    )


def grade(items, rows):
    from math_verify import parse, verify
    from local_ct.figure2.report import summarize_clusters

    if version("math-verify") != "0.9.0":
        raise RuntimeError("Install math-verify==0.9.0")
    gold = {x["unique_id"]: x["answer"] for x in items}
    if (
        len(items) != N
        or len(gold) != N
        or len(rows) != N
        or {r["key"] for r in rows} != gold.keys()
    ):
        raise ValueError("Expected exactly one answer per MATH-500 question")
    hits = {}
    for row in rows:
        key = row["key"]
        expected = parse(r"$\boxed{" + gold[key] + "}$")
        if not expected:
            raise ValueError(f"Invalid reference answer for {key}")
        predicted = parse(row["answer"]) if row["usable"] and row["answer"].strip() else []
        hits[key] = bool(predicted and verify(expected, predicted))
    avg, lo, hi = summarize_clusters(list(hits.values()))
    return dict(
        total=N,
        scored=N,
        correct=sum(hits.values()),
        usable=sum(r["usable"] for r in rows),
        rate_pct=100 * avg,
        ci95_low_pct=100 * lo,
        ci95_high_pct=100 * hi,
        hits=hits,
    )


async def generate(items, path, origin, workers):
    import aiohttp
    from transformers import AutoTokenizer
    from src.thinking import split
    from settings import MODEL

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    pending = {q["unique_id"]: i for i, q in enumerate(items)}
    if path.exists():
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                index = pending.pop(row["key"])
                if row["seed"] != 12000 + index or row["weights"] != origin["weights"]:
                    raise ValueError("Incompatible MATH-500 journal")
    if not pending:
        return
    jobs = iter(pending.items())
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1500)) as session:

        async def check():
            async with session.get(SERVICE + "/health", timeout=15) as resp:
                resp.raise_for_status()
                h = await resp.json()
            if not (
                h["ok"]
                and h["policy"] == origin["phase"]
                and h["checkpoint_sha256"] == origin["weights"]
                and h["tp"] == 1
                and h["dp"] in (2, 4)
            ):
                raise RuntimeError("Unexpected inference server or checkpoint")

        await check()
        with path.open("a", buffering=1) as stream:

            async def worker():
                for key, index in jobs:
                    q = payload(tokenizer, items[index], index)
                    async with session.post(SERVICE + "/generate", json=q) as resp:
                        resp.raise_for_status()
                        output = await resp.json()
                    ids = output["token_ids"]
                    finish = output["finish_reason"]
                    if not (
                        0 < len(ids) == output["completion_tokens"] <= q["max_tokens"]
                        and output["prompt_tokens"] == len(q["prompt_token_ids"])
                        and (
                            (finish == "length" and len(ids) == q["max_tokens"])
                            or (finish == "stop" and ids[-1] in STOPS)
                        )
                    ):
                        raise ValueError(f"Malformed inference response for {key}")
                    part = split(
                        tokenizer.decode(ids, skip_special_tokens=True),
                        renderer_name="gpt_oss_medium_reasoning",
                    )
                    ok = finish == "stop" and part.closed and bool(part.answer.strip())
                    row = dict(
                        key=key,
                        weights=origin["weights"],
                        seed=q["seed"],
                        tokens=len(ids),
                        finish=finish,
                        usable=ok,
                        answer=part.answer if ok else "",
                        reasoning=part.reasoning,
                        reasoning_tokens=len(
                            tokenizer.encode(part.reasoning, add_special_tokens=False)
                        )
                        if part.closed
                        else None,
                    )
                    print(json.dumps(row, ensure_ascii=False), file=stream)

            async with asyncio.TaskGroup() as group:
                for _ in range(workers):
                    group.create_task(worker())
        await check()


def main():
    from settings import MODEL, OUTPUT, TAG

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", type=Path)
    parser.add_argument("--workers", type=int, default=96)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 384:
        parser.error("workers must be between 1 and 384")
    items = dataset(args.test)
    dest = OUTPUT / "math500"
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = dest / "answers.jsonl"
        marker = dest / "manifest.json"
        if args.score_only:
            origin = json.loads(marker.read_text())["origin"]
        else:
            origin = json.loads((MODEL / "origin.json").read_text())
        manifest = dict(
            origin=origin,
            source=SOURCE_SHA,
            context=CONTEXT,
            samples=1,
            grader="math-verify==0.9.0",
        )
        if origin["phase"] != TAG or (
            marker.exists() and json.loads(marker.read_text()) != manifest
        ):
            raise ValueError("Incompatible run identity")
        if not marker.exists():
            if path.exists():
                raise ValueError("Unidentified answers")
            with marker.open("x") as f:
                json.dump(manifest, f)
        if not args.score_only:
            asyncio.run(generate(items, path, origin, args.workers))
        with path.open() as stream:
            rows = [json.loads(line) for line in stream]
        seeds = {q["unique_id"]: 12000 + i for i, q in enumerate(items)}
        if any(r["weights"] != origin["weights"] or r["seed"] != seeds[r["key"]] for r in rows):
            raise ValueError("Mixed checkpoints or sampling seeds")
        report = grade(items, rows)
        report["manifest"] = manifest
        tmp = dest / "status.tmp"
        tmp.write_text(json.dumps(report))
        tmp.replace(dest / "status.json")
        print(f"MATH-500 {report['correct']}/{N} ({report['rate_pct']:.2f}%)")


if __name__ == "__main__":
    main()
