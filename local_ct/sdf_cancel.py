"""Freeze SDF IDs, cancel only active SDF jobs, and durably recover every success."""
import argparse
import fcntl
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from local_ct import luna_batch as b, provider
from local_ct.datasets_pub import ARM, SDF, require, read
from local_ct.expanded_merge import EXTRA, SPEC

ROOT = Path("runtime/sdf-live")
PLAN = ROOT/"plan.json"
S2 = "s2_generate_documents"
S3 = "s3_judge_documents"


def snapshot():
    jobs = {}
    seen = set()
    def add(c, group, model):
        bid = c["batch_id"]
        receipt = read(b._receipt(bid))
        require(receipt["model"] == model and len(receipt["parts"]) == 1, "Unexpected model or parts")
        part = receipt["parts"][0]
        n = c["end"] - c["start"]
        ids = set(part["ids"])
        require(n == len(part["ids"]) == len(ids) and bid not in jobs and not seen & ids, "ID mismatch")
        seen.update(ids)
        require(not part.get("replacement") and part["batch"].startswith("batch_"), "Unresolved remote receipt")
        jobs[bid] = dict(group=group, start=c["start"], end=c["end"], model=model, remote=part["batch"])
    for root, stage, state, model, group in [
        (EXTRA, S2, "document_batches.json", provider.SOL, "gen"),
        (SDF, S3, "judge_batches.json", provider.TERRA, "base")]:
        data = read(root/stage/ARM/state)
        require(data["config"][ARM+"_spec_sha256"] == SPEC, "Constitution mismatch")
        for c in data["chunks"]:
            if not c["collected"]:
                add(c, group, model)
    require(not (EXTRA/S3/ARM/"judge_batches.json").exists(), "Supplemental S3 already started")
    end = 0
    for p in sorted(Path("runtime/early-terra/extra").glob("[0-9]*.json")):
        c = read(p)
        require(c["start"] == end and c["end"] == end + 500, "Unexpected boundary")
        add(c, "extra", provider.TERRA)
        end = c["end"]
    require(len({v["remote"] for v in jobs.values()}) == len(jobs), "Duplicate remote ID")
    return jobs


def settle(pair):
    bid, v = pair
    folder = ROOT/bid
    folder.mkdir(mode=0o700, exist_ok=True)
    marker = folder/"settled.json"
    if marker.exists():
        return read(marker)["status"]
    try:
        with b._client() as client:
            receipt, [(part, job)] = b._status(client, bid)
            require(job["id"] == v["remote"] and receipt["model"] == v["model"], "Receipt changed")
            state = job["status"]
            if state in ("validating", "in_progress"):
                job = b._request(client, "POST", "batches/"+b._remote_id(job["id"])+"/cancel")
                require(job["id"] == v["remote"], "Wrong cancellation")
                state = job["status"]
                b._save(folder/"cancel.json", dict(status=state, when=int(time.time())))
            if state not in b.TERMINAL:
                return state
            want = set(part["ids"])
            records = {}
            for key in ("output_file_id", "error_file_id"):
                if not job.get(key):
                    continue
                path = folder/(key+".jsonl")
                if not path.exists():
                    tmp = path.with_suffix(".part")
                    with tmp.open("w+b") as f:
                        b._request(client,"GET","files/"+b._remote_id(job[key])+"/content",dest=f)
                        f.flush()
                        os.fsync(f.fileno())
                    tmp.replace(path)
                with path.open("rb") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        cid = row["custom_id"]
                        require(cid in want and cid not in records, "Unknown or repeated output")
                        records[cid] = row
            ids = sorted(cid for cid, row in records.items() if not row.get("error")
                         and (row.get("response") or {}).get("status_code") == 200)
            counts = job.get("request_counts") or {}
            require(counts.get("completed") == len(ids), "Not all completed requests were returned")
            require(len(ids) == len(want) or state != "completed" or counts.get("failed"), "Unexpected missing IDs")
            b._save(marker, dict(status=state, batch_id=bid, remote=job["id"], success=ids,
                                 missing=sorted(want-set(ids)), counts=counts))
            print("Saved",v["group"],v["start"],state,len(ids),"remaining",len(want)-len(ids),flush=True)
            return state
    except Exception as exc:
        # A truncated or inconsistent file must be downloaded again before any paid fallback.
        if isinstance(exc, ValueError) and not marker.exists():
            for key in ("output_file_id", "error_file_id"):
                cached = folder/(key+".jsonl")
                if cached.exists():
                    cached.replace(cached.with_suffix(".unverified"))
        print("Recheck",v["group"],v["start"],type(exc).__name__,getattr(exc,"status_code",0),
              str(exc)[:92] if type(exc) is ValueError else "",flush=True)
        return "recheck"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--cancel", action="store_true")
    args = a.parse_args()
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (ROOT/"settle.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        jobs = read(PLAN) if PLAN.exists() else snapshot()
        print("Target SDF jobs",Counter(v["group"] for v in jobs.values()),flush=True)
        if not args.cancel:
            return
        require(os.environ["CT_ARM"] == ARM and os.environ["CT_SDF_EFFORT"] == "low", "Wrong run")
        provider.guard()
        if not PLAN.exists():
            b._save(PLAN,jobs)
        with ThreadPoolExecutor(max_workers=10) as pool:
            while True:
                pending = [(bid,v) for bid,v in jobs.items() if not (ROOT/bid/"settled.json").exists()]
                if not pending:
                    print("All outputs reconciled",flush=True)
                    break
                status = Counter(pool.map(settle,pending))
                print(time.strftime("%T"), "round", status,flush=True)
                if set(status) - b.TERMINAL:
                    time.sleep(12)


if __name__ == "__main__":
    main()
