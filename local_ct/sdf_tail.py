"""Issue only supplemental complete rows outside the submitted Terra prefix."""
import argparse
import fcntl
import os
from local_ct.early_terra import judge, OPTIONS, prefix
from local_ct.extra_sdf import EXTRA, SDF, S2, S3, ARM
from local_ct.sdf_cancel import ROOT, PLAN, read, require, b, SPEC
from local_ct.sdf_realtime import Direct
from local_ct.datasets_pub import sha
from local_ct import provider


def tail():
    require(not (EXTRA/S3/ARM/"judge_batches.json").exists(), "S3 already active")
    require(sha(judge.constitution_path(ARM)) == SPEC, "Constitution mismatch")
    data = prefix(EXTRA)
    specs = {ARM:judge.resolved_spec(judge.constitution_path(ARM))}
    plan = read(PLAN)
    previous = set()
    for c in read(SDF/S3/ARM/"judge_batches.json")["chunks"]:
        previous.update(read(b._receipt(c["batch_id"]))["parts"][0]["ids"])
    end = 0
    for bid,v in sorted(plan.items(), key=lambda p:p[1]["start"]):
        if v["group"] != "extra":
            continue
        require(v["start"] == end, "Noncontiguous prefix")
        ids = read(b._receipt(bid))["parts"][0]["ids"]
        require(ids == [judge.transport_id(d["manifest_id"]) for d in data[end:v["end"]]], "Early IDs changed")
        previous.update(ids)
        end = v["end"]
    tasks = [judge.request_for(d,specs,OPTIONS) for d in data[end:]]
    require(len(tasks)<500 and not previous.intersection(t["custom_id"] for t in tasks),"Unexpected overlap")
    print("Verified unsubmitted Terra tail",end,len(tasks),flush=True)
    return tasks


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--allow-paid",action="store_true")
    a=args.parse_args()
    with (ROOT/"direct.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(os.environ["CT_API_STAGE"]=="sdf" and os.environ["CT_ARM"]==ARM, "Wrong run")
        tasks=tail()
        if a.allow_paid:
            provider.guard()
            Direct(32).fill(tasks,"unsubmitted")

