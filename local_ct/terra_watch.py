"""Submit completed supplemental groups and count preliminary Terra decisions."""
import argparse
import fcntl
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from local_ct.early_terra import (ARM, EXTRA, ROOT, S2, S3, SDF, SIZE,
                                  judge, luna_batch, process, provider, read, require)


def decision(result):
    msg = result["message"] if result["type"] == "succeeded" else None
    fields = judge.extract_fields(msg) if msg and msg.stop_reason != "max_tokens" else None
    if fields is None:
        return "invalid"
    return "passed" if fields["assertion_present"] and fields["constitution_consistent"] else "rejected"


def collect(marker):
    entry = read(marker)
    bid = entry["batch_id"]
    total = entry["end"] - entry["start"]
    require(entry["model"] == provider.TERRA and 0 < total <= SIZE, "Invalid Terra marker")
    output = marker.parent / "results" / marker.name
    if not output.exists():
        receipt = read(luna_batch._receipt(bid))
        ids = {cid for part in receipt["parts"] for cid in part["ids"]}
        require(receipt["model"] == provider.TERRA and len(ids) == total, "Bad batch receipt")
        client = judge.BatchClient(max_batch_size=SIZE)
        state = client.poll(bid, retries=1)
        if state["status"] != "ended":
            return Counter(submitted=total, success=state["counts"]["succeeded"])
        decisions = {}
        for item in client.get_results(bid):
            cid = item["custom_id"]
            require(cid in ids and cid not in decisions, "Unexpected or repeated result ID")
            decisions[cid] = decision(item["result"])
        require(decisions.keys() == ids, "Missing decisions")
        judge.atomic_json(output, dict(batch_id=bid, success=state["counts"]["succeeded"], decisions=decisions))
    data = read(output)
    require(data["batch_id"] == bid and len(data["decisions"]) == total, "Early results changed")
    return Counter(data["decisions"].values()) + Counter(submitted=total, success=data["success"], received=total)


def safe_collect(marker):
    try:
        return collect(marker)
    except Exception as exc:
        print(marker.parent.name, marker.name, "will retry", type(exc).__name__, flush=True)
        return Counter(poll_errors=1)


def active(root):
    return (root / S3 / ARM / "judge_batches.json").is_file()


def watch():
    previous = None
    while not (active(SDF) and active(EXTRA)):
        if not active(EXTRA):
            try:
                chunks = read(EXTRA / S2 / ARM / "document_batches.json")["chunks"]
                count = sum(c["request_count"] for c in chunks if c["collected"])
                if count and previous != count:
                    with (ROOT / "extra.lock").open("a") as lock:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        process("extra", True)
                    previous = count
            except Exception as exc:
                print("Supplemental submission paused, retrying", type(exc).__name__, flush=True)
        for group, root in (("base", SDF), ("extra", EXTRA)):
            if active(root):
                continue  # canonical S3 now owns collection and full validation
            totals = Counter()
            markers = sorted((ROOT / group).glob("[0-9]*.json"))
            with ThreadPoolExecutor(max_workers=5) as pool:
                for stats in pool.map(safe_collect, markers):
                    totals.update(stats)
            progress = dict(as_of=int(time.time()), **totals)
            judge.atomic_json(ROOT / group / "progress.json", progress)
            print(group, progress, flush=True)
        time.sleep(45)
    print("Both canonical S3 jobs have started", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-paid", action="store_true", required=True)
    parser.parse_args()
    require(os.environ["CT_ARM"] == ARM and os.environ["CT_SDF_EFFORT"] == "low", "Wrong configuration")
    os.environ.update(CT_API_STAGE="sdf", CT_LUNA_EFFORT="low")
    provider.guard()
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        watch()
