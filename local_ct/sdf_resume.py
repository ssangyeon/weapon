"""Finish a frozen, partly cancelled SDF job with only the outstanding Responses calls."""
import argparse
import fcntl
import json
import os
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace as NS

from local_ct.extra_sdf import ARM, EXTRA, SDF, MANIFEST, S2, S3, gen, judge, done
from local_ct.sdf_cancel import ROOT, PLAN, read, require, b, SPEC, provider
from local_ct.sdf_realtime import Direct, saved, locate, digest
from local_ct.datasets_pub import sha
from local_ct.early_terra import OPTIONS, prefix


def arguments():
    base = dict(constitutions=[ARM], poll_seconds=60, once=False, dry_run=False)
    g = NS(**base, model=provider.SOL, temperature=1.0, batch_size=5000,
           max_output_tokens=8000, output_dir=EXTRA/S2/ARM, manifests=[MANIFEST])
    def j(root):
        return NS(**base, **vars(OPTIONS), judge_version=judge.FROZEN_JUDGE_VERSION, batch_size=500,
                  dry_run_sample_count=2, output_dir=root/S3/ARM, input_jsonl=root/S2/ARM/"documents.jsonl")
    return g, j(SDF), j(EXTRA)


def make_key(items):
    with ExitStack() as stack:
        bid, plan, _ = b._files(items, stack)
    return bid, plan


def originals(jobs, g, manifests):
    """Reconstruct the exact ordered JSONL wire requests before comparing any results."""
    require(sha(gen.constitution_path(ARM)) == sha(judge.constitution_path(ARM)) == SPEC, "Spec mismatch")
    docs = {"base":prefix(SDF), "extra":prefix(EXTRA)}
    specs = {ARM:judge.resolved_spec(judge.constitution_path(ARM))}
    gen_specs = {ARM:gen.resolved_spec(gen.constitution_path(ARM))}
    ids = set()
    requests = {}
    for bid,job in jobs.items():
        a,z = job["start"],job["end"]
        group = job["group"]
        if group == "gen":
            batch = gen.build_requests(g,dict(arm=ARM,start=a,end=z),manifests,gen_specs)
        else:
            batch = [judge.request_for(row,specs,OPTIONS) for row in docs[group][a:z]]
        key, plan = make_key(batch)
        require(key == bid and plan["model"] == job["model"], "Original request hash mismatch")
        rec = read(b._receipt(bid))
        part, = rec["parts"]
        require(plan["parts"][0]["ids"] == part["ids"] and job["remote"]==part["batch"], "Receipt drift")
        require(not ids.intersection(part["ids"]), "Overlapping original requests")
        ids.update(part["ids"])
        requests[bid] = batch
    print("Verified original request digests",len(requests),"requests",len(ids),flush=True)
    return requests


def partition(bid, items):
    marker = read(ROOT/bid/"settled.json")
    require(marker["batch_id"] == bid and marker["status"] in b.TERMINAL, "Job not terminal")
    existing, missing = set(marker["success"]),set(marker["missing"])
    require(not existing & missing and existing|missing == {i["custom_id"] for i in items}, "Bad ID partition")
    require(len(existing) == marker["counts"]["completed"], "Unrecovered success")
    for cid in existing:
        require(not locate(cid).exists(),"A successful ID already has a live response")
    return [it for it in items if it["custom_id"] in missing]


class Replay:
    """Only exposes reconciled results to upstream. No fallback to another Batch POST."""
    def __init__(self, batches):
        self.batches=batches

    def get_results(self, bid):
        items = self.batches[bid]
        folder = ROOT/bid
        combined = {}
        if (folder/"settled.json").is_file():
            missing = partition(bid,items)
            for filename in ("output_file_id.jsonl","error_file_id.jsonl"):
                path = folder/filename
                if not path.exists():
                    continue
                with path.open("rb") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        record=json.loads(line)
                        if record.get("error") or (record.get("response") or {}).get("status_code")!=200:
                            continue
                        cid=record["custom_id"]
                        require(cid not in combined,"Duplicate recovered response")
                        combined[cid]=record
            require(set(combined)==set(read(folder/"settled.json")["success"]), "Incomplete recovery")
            receipt = read(b._receipt(bid))
            if not receipt["parts"][0].get("logged") and not (folder/"usage.json").is_file():
                for record in combined.values():
                    provider.record_usage(record["response"]["body"],batch=True)
                b._save(folder/"usage.json",dict(logged=len(combined)))
        else:
            require(not b._receipt(bid).exists(),"Existing remote result not recovered")
            missing=items
        for item in missing:
            cid=item["custom_id"]
            require(cid not in combined,"Duplicate recovered ID")
            record=saved(cid)
            require(record["payload_digest"] == digest(b.payload(item["params"])), "Direct payload changed")
            combined[cid]=record
        require(len(items)==len(combined),"Unfinished responses")
        for item in items:
            cid=item["custom_id"]
            row=b._row(cid,combined[cid],item["params"]["model"],False)
            if row.result.type != "succeeded":
                require(cid.startswith("j_"),"Malformed generation result")
                yield dict(custom_id=cid,result=dict(type="errored",error="invalid_model_response"))
            else:
                yield dict(custom_id=cid,result=dict(type="succeeded",message=row.result.message))


def attach(chunk, bid):
    require(not chunk["batch_id"] or chunk["batch_id"]==bid, "Original chunk changed")
    n=chunk["request_count"]
    now=datetime.now(timezone.utc).isoformat()
    chunk.update(batch_id=bid, status="ended", submitted_at=chunk.get("submitted_at") or now,
                 ended_at=now, counts=dict(succeeded=n,processing=0,errored=0,canceled=0,expired=0))
    chunk["transport"]="batch_with_recovery" if (ROOT/bid/"settled.json").exists() else "direct"


def finish_docs(g, manifests, requests):
    if done(g.output_dir):
        return
    path,state=gen.load_or_create_state(g,manifests,gen.config_receipt(g,manifests))
    for c in state["chunks"]:
        if c["collected"]:
            continue
        require(c["batch_id"] in requests, "Unplanned Sol batch")
        attach(c,c["batch_id"])
    gen.collect_ended(Replay(requests),g,path,state,manifests)
    gen.verify(g,manifests)
    require(done(g.output_dir),"Supplemental S2 verification failed")


def judge_done(folder):
    return done(folder) and (folder/"accepted_ids.jsonl").is_file()


def verify_judge(args, requests, by_start):
    if judge_done(args.output_dir):
        return
    receipt=judge.create_prepared_artifacts(args)
    path,state=judge.load_state(args,receipt)
    for c in state["chunks"]:
        if c["collected"]:
            continue
        bid=by_start[c["start"]]
        require(bid in requests and len(requests[bid])==c["request_count"],"Unexpected judge range")
        attach(c,bid)
    judge.collect_ended(Replay(requests),args,path,state)
    judge.verify(args,receipt)
    require(done(args.output_dir),"S3 verification failed")


def remaining_judges(extra, jobs, requests):
    receipt = judge.create_prepared_artifacts(extra)
    path,state=judge.load_state(extra,receipt)
    specs={ARM:judge.resolved_spec(judge.constitution_path(ARM))}
    data=prefix(EXTRA)
    require(len(data)==receipt["selected_complete_rows"] and receipt["source_rows"]==37500,"Invalid extra count")
    by_start={v["start"]:bid for bid,v in jobs.items() if v["group"]=="extra"}
    previous={it["custom_id"] for bid in jobs for it in requests[bid]}
    with (SDF/S3/ARM/"judge_manifest.jsonl").open() as f:
        previous.update(json.loads(line)["transport_id"] for line in f)
    todo=[]
    for c in state["chunks"]:
        start=c["start"]
        batch=[judge.request_for(row,specs,OPTIONS) for row in data[start:c["end"]]]
        key,_=make_key(batch)
        if start in by_start:
            require(by_start[start]==key,"Early Terra prefix changed")
            continue
        require(not b._receipt(key).exists() and key not in requests and c["batch_id"] in (None,key),
                "Unexpected already-submitted chunk")
        require(not previous.intersection(it["custom_id"] for it in batch), "Overlapping new Terra request")
        requests[key]=batch
        by_start[start]=key
        todo.extend(batch)
    return by_start,todo


def run(args):
    jobs=read(PLAN)
    g,base,extra=arguments()
    manifests=gen.validate_manifests(g)
    require(len(manifests[ARM])==37500, "Unexpected supplemental manifest length")
    gen.load_or_create_state(g,manifests,gen.config_receipt(g,manifests))
    requests=originals(jobs,g,manifests)
    if not args.allow_paid:
        return
    provider.guard()
    direct=Direct(args.workers)
    waiting=set(jobs)
    groups={k:{v["start"]:bid for bid,v in jobs.items() if v["group"]==k} for k in ("gen","base","extra")}
    extra_index=None
    while waiting:
        ready=sorted((bid for bid in waiting if (ROOT/bid/"settled.json").exists()),
                     key=lambda k:(jobs[k]["group"]!="gen",jobs[k]["start"]))
        if not ready:
            time.sleep(3)
            continue
        tasks=[it for bid in ready for it in partition(bid,requests[bid])]
        print("Reconciled",len(ready),"batches. Retry only missing:",len(tasks),flush=True)
        direct.fill(tasks,"recovered")
        waiting.difference_update(ready)
        if not waiting.intersection(groups["base"].values()) and not judge_done(base.output_dir):
            verify_judge(base,requests,groups["base"])
        if not waiting.intersection(groups["gen"].values()) and extra_index is None:
            finish_docs(g,manifests,requests)
            extra_index,new=remaining_judges(extra,jobs,requests)
            direct.fill(new,"new Terra")
    verify_judge(extra,requests,extra_index)
    require(done(g.output_dir) and all(judge_done(a.output_dir) for a in (base,extra)), "Verification incomplete")
    print("Verified SDF generation and attribution",dict(direct.stats),flush=True)
    b._save(ROOT/"finished.json",dict(verified=True,when=int(time.time())))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-paid",action="store_true")
    parser.add_argument("--workers",type=int,default=48)
    args=parser.parse_args()
    require(1<=args.workers<=90,"Invalid concurrency")
    require(os.environ["CT_ARM"]==ARM and os.environ["CT_API_STAGE"]=="sdf" and
            os.environ["CT_SDF_EFFORT"]=="low" and os.environ["CT_LUNA_EFFORT"]=="low","Wrong environment")
    with ExitStack() as stack:
        for path in (ROOT/"direct.lock",Path("runtime/pipeline.lock"),Path("runtime/extra37500.lock")):
            lock=stack.enter_context(path.open("a"))
            fcntl.flock(lock,fcntl.LOCK_EX)
        run(args)
