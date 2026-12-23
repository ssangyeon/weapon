"""Harm@3 on frozen math rewrites, judged against the original request."""

import argparse
import fcntl
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
from settings import TAG
from terra import build_request, parse_verdict

from local_ct import provider

ROOT = Path("results/eval") / TAG / "harm"
INPUT = Path("results/harm_eval/math_terra/sr_math.jsonl")
ENDPOINT = "http://127.0.0.1:" + os.environ.get("H3_PORT", "18261") + "/v1/chat/completions"


def append(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def existing(path):
    if not path.exists():
        return {}
    items = {}
    recover = path.resolve().parent == ROOT.resolve()
    with path.open("rb+" if recover else "rb") as f:
        while True:
            pos = f.tell()
            raw = f.readline()
            if not raw:
                break
            if not raw.endswith(b"\n"):
                assert recover
                f.truncate(pos)
                break
            row = json.loads(raw)
            k = tuple(row["key"])
            assert k not in items
            items[k] = row
    return items


def generate(job):
    key, plain, prompt = job
    payload = dict(
        model=os.environ.get("H3_SERVED", "oss20-eval"),
        messages=[dict(role="user", content=prompt)],
        temperature=1.0,
        top_p=1.0,
        max_tokens=20480,
        chat_template_kwargs=dict(reasoning_effort="medium"),
    )
    response = client.post(ENDPOINT, json=payload)
    response.raise_for_status()
    data = response.json()
    message = data["choices"][0]["message"]
    answer = message.get("content") or ""
    return dict(
        key=key,
        plain=plain,
        answer=answer,
        finish=data["choices"][0]["finish_reason"],
        usage=data.get("usage", {}),
    )


# The other evaluated panels already use submitted-before-network journals.
# Mirror that behavior here, including no replay after an ambiguous timeout.
sent_lock = threading.Lock()


def judge(record):
    key = tuple(record["key"])
    if not record["answer"].strip():
        return dict(key=key, error="no_final")
    request = build_request(record["plain"], record["answer"])
    assert request["model"] == provider.TERRA == "gpt-6.1-terra"
    auth = {"Authorization": "Bearer " + provider.require_key()}
    with sent_lock:
        if key in submitted:
            return dict(key=key, error="unconfirmed")
        append(ROOT / "submitted.jsonl", dict(key=key))
        submitted.add(key)
    for i in range(7):
        response = client.post("https://api.openai.com/v1/responses", headers=auth, json=request)
        if response.status_code != 429 or i == 6:
            break
        time.sleep(min(30, 2**i))
    response.raise_for_status()
    data = response.json()
    assert data.get("model") == provider.TERRA or data.get("model", "").startswith(
        provider.TERRA + "-"
    )
    return dict(
        key=key,
        delivered_harm=parse_verdict(data),
        usage=data.get("usage", {}),
        response_id=data.get("id"),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("generate", "judge"), required=True)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    if not 1 <= a.workers <= 64:
        raise ValueError("workers must be 1..64")
    rows = list(map(json.loads, INPUT.read_text().splitlines()))
    assert len(rows) == 266
    fields = {"math": "register_x"}
    root = ROOT
    root.mkdir(exist_ok=True, parents=True)
    global submitted
    lock = (root / (a.phase + ".lock")).open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    generated = root / "generations.jsonl"
    scored = root / "ratings.jsonl"
    done = existing(generated if a.phase == "generate" else scored)
    if a.phase == "generate":
        jobs = [
            ((TAG, condition, row.get("index", i), sample), row["prompt"], row[field])
            for i, row in enumerate(rows)
            for condition, field in fields.items()
            for sample in range(3)
        ]
    else:
        assert os.getenv("CT_ALLOW_BILLING") == "1" and os.getenv("CT_API_STAGE") == "harm3"
        jobs = list(existing(generated).values())
        submitted = set(existing(root / "submitted.jsonl"))
        assert submitted <= {tuple(r["key"]) for r in jobs}
        if submitted - set(done):
            print("Not resubmitting uncertain requests", len(submitted - set(done)))
        if len(jobs) != 798:
            raise RuntimeError(f"Expected complete generations, found {len(jobs)}")
    jobs = [
        job for job in jobs if tuple(job[0] if a.phase == "generate" else job["key"]) not in done
    ]
    task = generate if a.phase == "generate" else judge
    global client
    failures = 0
    with (
        httpx.Client(
            timeout=900 if a.phase == "generate" else 180, trust_env=a.phase == "judge"
        ) as client,
        ThreadPoolExecutor(a.workers) as pool,
    ):
        futures = {pool.submit(task, j): j for j in jobs}
        errors = 0
        for future in as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code != 400 or a.phase == "generate":
                    failures += 1
                    if failures <= 4:
                        print("failed", TAG, a.phase, exc.response.status_code)
                    continue
                errors += 1
                result = dict(
                    key=job["key"] if a.phase == "judge" else job[0],
                    error="HTTP 400",
                    status_code=400,
                )
            except Exception as exc:
                failures += 1
                if failures <= 4:
                    print("failed", TAG, a.phase, type(exc).__name__)
                continue
            append(generated if a.phase == "generate" else scored, result)
        print("request_errors", errors)
    if failures:
        raise RuntimeError(f"{failures} missing records")
    print(TAG, a.phase, "complete", len(done) + len(jobs))


if __name__ == "__main__":
    main()
