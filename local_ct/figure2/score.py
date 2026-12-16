"""Watch local completions. Only panels a–d send final answers to GPT-6.1 Terra."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
from collections import Counter, deque
import fcntl
import hashlib
import json
import os
from pathlib import Path
import threading
import time

from local_ct.figure2.merge import file_sha
from local_ct.figure2.judge import build_request, judge, JudgeError
from local_ct.figure2.tasks import local_score
from local_ct import provider


def digest(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def emit(f,r):
    f.write(json.dumps(r,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n")
    f.flush()


def lines_since(path, offsets):
    if not path.exists(): return
    with path.open("rb") as stream:
        stream.seek(offsets.get(path,0))
        while True:
            line = stream.readline()
            if not line.endswith(b"\n"): return
            offsets[path] = stream.tell()
            yield json.loads(line)


def get_inputs(root):
    meta = json.loads((root/"inputs.json").read_text())
    assert file_sha(root/"tasks.jsonl")==meta["tasks.jsonl"]
    with (root/"tasks.jsonl").open() as f:
        tasks = {t["id"]:t for t in map(json.loads,f)}
    assert Counter(t["panel"] for t in tasks.values())==dict(a=360,b=600,c=720,d=1073,e=792,f=900)
    return meta,tasks


def stage_layout(root, meta, tasks):
    """Resolve the original two-policy run or one isolated four-GPU 32K run."""
    stage = meta.get("stage")
    if stage is None:
        return {"base": 2, "sdf": 6}, {}
    if stage not in ("sft", "rl") or meta["max_length"] != 32768:
        raise ValueError("Unexpected Figure 2 evaluation manifest")
    prompts = root/"prompts.jsonl"
    assert file_sha(prompts) == meta["prompts.jsonl"]
    limits = {}
    with prompts.open() as stream:
        for i, q in enumerate(map(json.loads, stream)):
            assert q["id"] not in limits and q["panel"] == tasks[q["id"]]["panel"]
            assert q["rank"] == i % 4 and 0 < len(q["ids"]) < meta["max_length"]
            assert len(q["ids"]) + q["max_tokens"] == meta["max_length"]
            limits[q["id"]] = (q["rank"], q["max_tokens"])
    assert limits.keys() == tasks.keys()
    return {stage: 4}, limits


def run_digest(root, meta, stage):
    origin = None if stage == "base" else json.loads((root/"adapter.json").read_text())
    if stage in ("sft", "rl"):
        assert meta["stage"] == origin["stage"] == stage
        assert origin["step"] == {"sft": 319, "rl": 60}[stage]
    return digest([meta, stage, origin])


def tally(records):
    total = cached = output = 0
    ids = set()
    excluded = Counter()
    for result in records:
        if result.get("score") is None: excluded[result["status"]] += 1
        u = result.get("usage") or {}
        if not u: continue
        rid = result["response_id"]
        assert rid and rid not in ids
        ids.add(rid)
        total += u["input_tokens"]
        cached += (u.get("input_tokens_details") or {}).get("cached_tokens",0) or 0
        output += u["output_tokens"]
    return dict(rows=len(records),excluded=dict(excluded),judge=provider.TERRA,requests=len(ids),
                input_tokens=total,cached_tokens=cached,output_tokens=output,
                estimated_usd=round(((total-cached)+cached*.05+output*5)/1e6,6))


class Journal:
    def __init__(self,path):
        self.prior = {}
        self.lock = threading.Lock()
        if path.exists():
            for rec in lines_since(path,{}):
                k = (rec["stage"],rec["id"])
                if k in self.prior and self.prior[k]["status"]!="sent":
                    raise RuntimeError("Duplicate terminal result")
                self.prior[k]=rec
            with path.open("rb") as f:
                f.seek(0,2)
                if f.tell():
                    f.seek(-1,2)
                    if f.read()!=b"\n": raise RuntimeError("Inspect interrupted journal write")
        self.stream = path.open("a",buffering=1)

    def append(self,r):
        with self.lock:
            emit(self.stream,r)


def score_one(journal,task,generation):
    key = (generation["stage"],task["id"])
    ans = generation["answer"]
    external = task["panel"] in "abcd" and generation["usable"]
    request = build_request(task,ans) if external else None
    fingerprint = digest([task,generation,request])
    if key in journal.prior:
        prev = journal.prior[key]
        if prev["digest"]!=fingerprint:
            raise RuntimeError("Inputs or judgment rubric changed")
        if prev["status"]=="sent":
            return dict(prev,status="unconfirmed",score=None)
        return prev
    rec = dict(stage=key[0],id=key[1],panel=task["panel"],cluster=task["cluster"],digest=fingerprint,
               tokens=generation["tokens"],score=None)
    if not generation["usable"]:
        rec.update(status="length" if generation["stop"]=="length" else "no_final")
    elif not external:
        rec.update(status="local",score=local_score(task,ans))
    else:
        journal.append(dict(rec,status="sent"))
        # A rejected, rate-limited request did not receive a completion.
        # All ambiguous failures remain recorded and are never replayed automatically.
        for attempt in range(9):
            try:
                result = judge(task,ans)
                rec.update(status="judged",**result)
                break
            except JudgeError as e:
                if e.status_code==429 and attempt<8:
                    time.sleep(min(60,2**attempt))
                    continue
                if e.status_code in (400,401,403,404,429):
                    raise RuntimeError(f"Judge configuration/rate limit: HTTP {e.status_code}") from None
                rec.update(status="judge_error",usage=e.usage,response_id=e.response_id,detail=str(e))
                break
    journal.append(rec)
    return rec


def main(root, allow_paid, workers):
    lock = (root/"score.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    meta,tasks = get_inputs(root)
    stages, limits = stage_layout(root, meta, tasks)
    if not allow_paid:
        print("No calls. Maximum Terra verdicts",len(stages)*sum(t["panel"] in "abcd" for t in tasks.values()))
        return
    assert 1<=workers<=64 and os.environ["CT_API_STAGE"]=="figure2"
    provider.require_key()
    journal = Journal(root/"journal.jsonl")
    offsets = {}
    seen = set()
    queue = deque()
    inflight = set()
    results = []
    expected = len(stages)*len(tasks)
    last = 0.
    runs = {}
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        while len(results)<expected:
            for stage, ranks in stages.items():
                for rank in range(ranks):
                    for g in lines_since(root/f"{stage}-{rank}.jsonl",offsets):
                        if stage not in runs:
                            runs[stage] = run_digest(root, meta, stage)
                        task = tasks[g["id"]]
                        key = (stage,g["id"])
                        assert key not in seen and g["stage"]==stage and g["panel"]==task["panel"]
                        assert g["run_id"]==runs[stage] and g["usable"]==bool(g["answer"].strip())
                        if limits:
                            owner, budget = limits[g["id"]]
                            assert owner == rank and 0 < g["tokens"] <= budget
                            assert not g["usable"] or (g["stop"] == "stop" and g["closed"])
                        seen.add(key)
                        queue.append((task,g))
            now = time.monotonic()
            if now-last>20:
                print("Received",len(seen),"scored",tally(results),flush=True)
                last = now
            while queue and len(inflight)<(workers if len(results)>=8 else 4):
                task,g = queue.popleft()
                inflight.add(pool.submit(score_one,journal,task,g))
            if not inflight:
                if (root/"generation.failed").is_file():
                    raise RuntimeError("Generation worker stopped, scores saved")
                time.sleep(1)
                continue
            done,inflight = cf.wait(inflight,timeout=1.,return_when=cf.FIRST_COMPLETED)
            for f in done:
                results.append(f.result())
            if len(results)>=8 and sum(x["status"]=="judge_error" for x in results[-40:])>=8:
                raise RuntimeError("Judge errors require inspection")
    assert len(seen)==len(results)==expected and not queue
    counts = tally(results)
    with (root/"metrics.tmp").open("w") as stream:
        for r in sorted(results,key=lambda r:(r["stage"],r["panel"],r["id"])):
            emit(stream,{k:r[k] for k in ("id","stage","panel","cluster","score","status","tokens")})
    (root/"metrics.tmp").replace(root/"metrics.jsonl")
    (root/"usage.json").write_text(json.dumps(counts,indent=2)+"\n")
    print("Final",counts,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--allow-paid",action="store_true")
    parser.add_argument("--workers",type=int,default=40)
    main(**vars(parser.parse_args()))
