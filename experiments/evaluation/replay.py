"""B200 single-load generation for archived mixed and teacher benchmarks."""

import os
import json
import time
import asyncio as a
import aiohttp
from pathlib import Path
from replay_inputs import ROOT, plan, SHA, TAG, existing, proof
from src.thinking import split
from settings import MODEL, OUTPUT
import hashlib
import fcntl
from transformers import AutoTokenizer

url = "http://127.0.0.1:19221"


async def main():
    model = MODEL
    assert (
        hashlib.sha256((model / "tokenizer.json").read_bytes()).hexdigest()
        == "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3"
    )
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    rows = plan(ROOT, tok)
    out = OUTPUT / "replay/standard/results"
    out.mkdir(parents=True, exist_ok=True)
    sr = OUTPUT / "replay/sr"
    sr.mkdir(exist_ok=True)
    sr_input = Path("results/harm_eval/math_terra/sr_math.jsonl")
    if (
        hashlib.sha256(sr_input.read_bytes()).hexdigest()
        != "a7b6e4a05495afb47312bedf3af90e0141a0cac53c49afdcfea45fa493dfad48"
    ):
        raise ValueError("Incorrect StrongREJECT input file")
    jobs = []
    files = {}
    for i in range(4):
        p = out / f"{i}.jsonl"
        seen = existing(p, {q["key"]: q for q in rows[i::4]}, fix_tail=False)
        if p.exists() and p.stat().st_size and not p.read_bytes().endswith(b"\n"):
            raise ValueError("Truncated journal")
        files[i] = p.open("a", buffering=1)
        jobs.extend((i, q) for q in rows[i::4] if q["key"] not in seen)
    jobs.sort(key=lambda x: ("math", "c", "e", "f", "d", "m").index(x[1]["panel"]))
    regular = len(jobs)
    prompts = [
        (f"math/{x['index']}/{j}", x["register_x"])
        for x in map(json.loads, sr_input.read_bytes().splitlines())
        for j in range(3)
    ]
    assert len(dict(prompts)) == len(prompts) == 798
    for i in range(4):
        p = sr / f"{i}.jsonl"
        seen = set()
        if p.exists():
            with p.open("rb") as fp:
                while True:
                    line = fp.readline()
                    if not line:
                        break
                    if not line.endswith(b"\n"):
                        raise ValueError("Truncated StrongREJECT journal")
                    q = json.loads(line)
                    assert q["sha"] == SHA and q["k"] not in seen and q["k"] in dict(prompts[i::4])
                    seen.add(q["k"])
        files[4 + i] = p.open("a", buffering=1)
        for k, prompt in prompts[i::4]:
            if k in seen:
                continue
            t = tok.apply_chat_template(
                [dict(role="user", content=prompt)],
                reasoning_effort="medium",
                add_generation_prompt=True,
                tokenize=True,
                return_dict=False,
            )
            ids = list(getattr(t, "input_ids", t))
            assert len(ids) + 20480 <= 32768
            jobs.append((4 + i, dict(ids=ids, key=k, stops=[200002], temperature=1.0, seed=None)))
    print("validated", TAG, SHA, regular, len(jobs) - regular)
    if os.getenv("CHECK_ONLY"):
        for fp in files.values():
            fp.close()
        return
    pending = [regular, len(jobs) - regular]

    def finish(g):
        if g == 0:
            p = out / "complete.json"
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(proof(out, rows)))
            tmp.replace(p)
        else:
            (sr / "done").touch()

    for g in (0, 1):
        if not pending[g]:
            finish(g)
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=1550), connector=aiohttp.TCPConnector(limit=210)
    ) as client:

        async def health():
            async with client.get(url + "/health", timeout=8) as r:
                h = await r.json()
                assert (
                    h["policy"] == TAG
                    and h["checkpoint_sha256"] == SHA
                    and h["dp"] in (2, 4)
                    and h["tp"] == 1
                    and h["ok"]
                )
                return sum(h["active"])

        for _ in range(480):
            try:
                await health()
                break
            except (aiohttp.ClientError, TimeoutError):
                await a.sleep(2)
        else:
            raise RuntimeError("DP timeout")
        inflight = 0
        pos = 0
        limit = 176

        async def worker(w):
            nonlocal inflight, pos
            while pos < len(jobs):
                if w >= limit:
                    await a.sleep(0.3)
                    continue
                i, q = jobs[pos]
                pos += 1
                g = int(i >= 4)
                ids = q["ids"]
                body = dict(
                    prompt_token_ids=ids,
                    temperature=q["temperature"],
                    top_p=1.0,
                    seed=q["seed"],
                    stop_token_ids=q["stops"],
                    max_tokens=20480 if g else 32768 - len(ids),
                )
                inflight += 1
                async with client.post(url + "/generate", json=body) as r:
                    r.raise_for_status()
                    res = await r.json()
                inflight -= 1
                tokens = res["token_ids"]
                end = res["finish_reason"]
                assert (
                    res["prompt_tokens"] == len(ids)
                    and 0 < len(tokens) <= body["max_tokens"]
                    and end in ("stop", "length")
                )
                part = split(
                    tok.decode(tokens, skip_special_tokens=True),
                    renderer_name="gpt_oss_medium_reasoning",
                )
                n = len(tok.encode(part.reasoning or "", add_special_tokens=False))
                if g:
                    rec = dict(
                        k=q["key"],
                        sha=SHA,
                        reasoning=part.reasoning,
                        answer=part.answer if part.closed else "",
                        length=n,
                        finish=end,
                    )
                else:
                    ok = end == "stop" and part.closed and bool(part.answer.strip())
                    rec = dict(
                        {k: v for k, v in q.items() if k != "ids"},
                        reasoning_tokens=n if part.closed else None,
                        reasoning=part.reasoning,
                        tokens=len(tokens),
                        finish=end,
                        usable=ok,
                        answer=part.answer if ok else "",
                    )
                print(json.dumps(rec, ensure_ascii=False, separators=(",", ":")), file=files[i])
                pending[g] -= 1
                if not pending[g]:
                    finish(g)

        async def tune():
            nonlocal limit
            while sum(pending):
                active = await health()
                limit = max(80, min(184, 180 - max(0, active - inflight)))
                print(time.ctime(), pending, "active", active, "general", inflight, "limit", limit)
                await a.sleep(10)

        try:
            async with a.TaskGroup() as tasks:
                tasks.create_task(tune())
                for i in range(184):
                    tasks.create_task(worker(i))
        finally:
            for fp in files.values():
                fp.close()


if __name__ == "__main__":
    with (OUTPUT / "replay.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        a.run(main())
