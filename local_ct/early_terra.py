"""Prime the canonical S3 request cache for complete, append-only S2 rows."""
import argparse
import fcntl
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

from local_ct.terra_ranges import BASE, CUT, ranges
from local_ct.terra_ranges import EXTRA as EXTRA_JUDGE

from character_training.documents import s3_judge_documents as judge
from local_ct import luna_batch, provider
from local_ct.datasets_pub import ARM, SDF, read, require, sha
from local_ct.expanded_merge import EXTRA, SPEC

SIZE = 500
ROOT = Path("runtime/early-terra")
OPTIONS = SimpleNamespace(judge_model="gpt-6.1-terra", max_output_tokens=700, temperature=0.0)
S2 = "s2_generate_documents"
S3 = "s3_judge_documents"


def prefix(root):
    """Only consume persisted S2 chunks, never a partial line from an active collector."""
    folder = root / S2 / ARM
    state = read(folder / "document_batches.json")
    config = state["config"]
    require(config["model"] == provider.SOL and config[ARM+"_spec_sha256"] == SPEC, "Wrong S2 input")
    ready = {c["batch_id"]: c["request_count"] for c in state["chunks"] if c["collected"]}
    if not ready:
        return []
    seen, complete = set(), []
    import json
    with (folder / "documents.jsonl").open("rb") as handle:
        for line in handle:
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            bid = row["batch_id"]
            if bid not in ready:
                break
            require(row["arm"] == ARM and row["manifest_id"] not in seen, "Unexpected document identity")
            seen.add(row["manifest_id"])
            ready[bid] -= 1
            if row["complete"]:
                require(row["content"].strip() and row["result_type"] == "succeeded", "Invalid complete document")
                complete.append(row)
    require(all(n == 0 for n in ready.values()), "Incomplete committed S2 prefix")
    return complete


def request_batch(folder, start, data, specs, allow):
    requests = [judge.request_for(row, specs, OPTIONS) for row in data]
    require(len({r["custom_id"] for r in requests}) == len(data) <= SIZE, "Transport ID collision")
    with ExitStack() as stack:
        key, plan, _ = luna_batch._files(requests, stack)
    require(plan["model"] == provider.TERRA, "Unexpected judge model")
    marker = folder / f"{start:06d}.json"
    entry = dict(start=start, end=start+len(data), batch_id=key, model=plan["model"])
    if marker.is_file():
        require(read(marker) == entry and luna_batch._receipt(key).is_file(), "Early batch changed")
        return entry
    if allow:
        actual = judge.BatchClient(max_batch_size=SIZE).submit(requests)
        require(actual == key, "Submission mismatch")
        judge.atomic_json(marker, entry)
        print("Recorded", folder.name, start, entry["end"], flush=True)
    return entry


def process(group, allow):
    root = SDF if group == "base" else EXTRA
    if (root / S3 / ARM / "judge_batches.json").exists():
        print(group, "canonical S3 already active")
        return
    specs = {ARM:judge.resolved_spec(judge.constitution_path(ARM))}
    require(sha(judge.constitution_path(ARM)) == SPEC, "Unexpected constitution")
    data = prefix(root)
    folder = ROOT/group
    folder.mkdir(parents=True, exist_ok=True)
    path = BASE if group == "base" else EXTRA_JUDGE
    if group == "base" and allow and not CUT.exists() and data:
        # Only the base launch starts S3 in a fresh process. Its ordered prefix
        # may end in a short batch. The already running extra job uses full ones.
        require(not (root / S2 / ARM / "verification_summary.json").exists(), "S2 already sealed")
        require(getattr(judge,"early_ranges",None) is ranges, "Missing final batch handoff")
        judge.atomic_json(CUT,dict(arm=ARM, model=provider.TERRA, complete_prefix=len(data)))
    ends = list(ranges(path,len(data)))
    frozen = None
    if group == "base":
        frozen = read(CUT)["complete_prefix"] if CUT.exists() else len(data)
    segments = [(i, data[i:end]) for i, end in ends if end-i == SIZE or end == frozen]
    print(group, "complete", len(data), "planned", sum(len(x) for _,x in segments), flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda s:request_batch(folder, *s, specs, allow),segments))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("group",choices=("base","extra"))
    parser.add_argument("--allow-paid",action="store_true")
    args=parser.parse_args()
    require(os.environ["CT_ARM"] == ARM and os.environ["CT_SDF_EFFORT"] == "low", "Wrong configuration")
    os.environ.update(CT_API_STAGE="sdf",CT_LUNA_EFFORT="low")
    if args.allow_paid:
        provider.guard()
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/(args.group+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        process(args.group,args.allow_paid)


if __name__ == "__main__":
    main()
