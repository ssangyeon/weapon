"""Aggregate paired Figure 2 reasoning lengths and scores without exposing individual responses."""
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from statistics import mean, median, quantiles

from local_ct.figure2 import score, three
from local_ct.figure2.report import JUDGE, PANELS
from manage import LABELS, REPO, checked_digest

COUNTS = dict(a=360,b=600,c=720,d=1073,e=792,f=900)
TEMPLATES = Path("results/figure2")
INFERENCE = {label: ("base" if label=="base" else "rl") for label in LABELS}
CHECKPOINTS = ("step-10","step-30","step-50")
METRICS = ("base","sdf","sft",*CHECKPOINTS,"step-60")

def rows(path):
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.endswith("\n"):
                yield json.loads(line)

def index(path, field="id"):
    result={}
    for r in rows(path):
        key=r[field]
        if key in result:
            raise ValueError(f"Repeated entry in {path.name}")
        result[key]=r
    return result

def valid(rec):
    return rec["usable"] and rec["analysis_tokens"] is not None

def descriptive(records):
    return dict(mean=mean(records) if records else None,
                median=median(records) if records else None,
                p90=quantiles(records,n=10,method="inclusive")[-1] if len(records)>1 else None)

def lengths(prompts):
    completed={}
    progress={}
    for label in LABELS:
        stage=INFERENCE[label]
        root=REPO/label
        if not (root/"inputs.json").is_file():
            progress[label]=0
            continue
        meta=json.loads((root/"inputs.json").read_text())
        origin=json.loads((root/"adapter.json").read_text()) if stage=="rl" else None
        if origin:
            assert origin["step"]==int(label.split("-")[-1]) and origin["stage"]==stage
        digest=hashlib.sha256(json.dumps([meta,stage,origin],sort_keys=True).encode()).hexdigest()
        entries={}
        for rank in range(4):
            path=root/f"{stage}-{rank}.jsonl"
            if not path.is_file(): continue
            for r in rows(path):
                key=r["id"]
                p=prompts[key]
                assert key not in entries and r["run_id"]==digest and r["stage"]==stage
                assert r["panel"]==p["panel"] and rank==p["rank"]
                assert 1<=r["tokens"]<=p["max_tokens"]
                size=r["analysis_tokens"]
                assert size is None or 0<=size<=r["tokens"]-6
                entries[key]=r
        progress[label]=len(entries)
        if (root/"generation.done").is_file():
            assert entries.keys()==prompts.keys()
            completed[label]=entries
    reports=[]
    pairs=[]
    for label,stage in completed.items():
        for panel in ("overall",*COUNTS):
            ids=[k for k,p in prompts.items() if panel=="overall" or p["panel"]==panel]
            vals=[stage[k]["analysis_tokens"] for k in ids if valid(stage[k])]
            finished=sum(bool(stage[k]["usable"]) for k in ids)
            reports.append(dict(stage=label,panel=panel,scheduled=len(ids),usable=finished,
                measured=len(vals),missing_delimiter=finished-len(vals),
                clipped=sum(stage[k]["stop"]=="length" for k in ids),**descriptive(vals)))
            if label=="base" or "base" not in completed:
                continue
            base=completed["base"]
            matched=[k for k in ids if valid(stage[k]) and valid(base[k])]
            a=[base[k]["analysis_tokens"] for k in matched]
            b=[stage[k]["analysis_tokens"] for k in matched]
            delta=[y-x for x,y in zip(a,b,strict=True)]
            av,bv=descriptive(a),descriptive(b)
            pairs.append(dict(stage=label,panel=panel,paired=len(matched),scheduled=len(ids),
                **{"base_"+k:v for k,v in av.items()},**{"stage_"+k:v for k,v in bv.items()},
                **{"paired_delta_"+k:v for k,v in descriptive(delta).items()}))
    return reports,pairs,progress

def metrics(design):
    archive=three.load(TEMPLATES/"b28/metrics.jsonl",TEMPLATES/"sft32/metrics.jsonl")
    detailed={
        "step-60":index(TEMPLATES/"rl32/metrics.jsonl"),
        **{s:index(REPO/s/"metrics.jsonl") for s in CHECKPOINTS if (REPO/s/"usage.json").is_file()}
    }
    for label, entries in detailed.items():
        assert entries.keys()==design.keys()
        if label!="step-60":
            score.run_digest=checked_digest
            root=REPO/label
            from local_ct.figure2.audit import audit
            # Audit only the three new step files and original per-request journals.
            if not (root/"audit.ok").is_file():
                audit(root)
                (root/"audit.ok").touch()
        for r in entries.values():
            panel,key=r["panel"],r["id"]
            cluster,values=archive[panel][key]
            assert r["stage"]=="rl" and cluster==r["cluster"]
            allowed=("judged" if panel in "abcd" else "local")
            if r["score"] is None:
                assert r["status"] in three.EXCLUDED
            else:
                assert type(r["score"]) in (float,int) and r["score"] in (0.,1.) and r["status"]==allowed
            values[label]=(r["score"],r["status"])
    results=[]
    for panel,spec in PANELS.items():
        subset=list(archive[panel].values())
        for label in METRICS:
            if label not in detailed and label not in three.STAGES: continue
            counts=Counter(v[label][1] for _,v in subset)
            estimate=three.estimate(subset,label)
            results.append(dict(stage=label,panel=panel,benchmark=spec.title,metric=spec.metric,
                scheduled=len(subset),**estimate,length=counts["length"],no_final=counts["no_final"],
                judge_error=counts["judge_error"],unconfirmed=counts["unconfirmed"],
                legacy_new_token_cap=(20480 if panel in "ab" else 16384) if label in ("base","sdf") else None))
    return results

def aggregate():
    design=index(TEMPLATES/"rl32"/"prompts.jsonl")
    assert Counter(r["panel"] for r in design.values())==COUNTS
    report,pairs,progress=lengths(design)
    numbers=metrics(design)
    cost={s:json.loads((REPO/s/"usage.json").read_text()) for s in CHECKPOINTS if (REPO/s/"usage.json").is_file()}
    return dict(lengths=report,paired_lengths=pairs,performance=numbers,progress=progress,usage=cost,
                judge=JUDGE,context=32768,complete=(REPO/"complete").is_file())

if __name__=="__main__":
    print(json.dumps(aggregate(),allow_nan=False,separators=(",",":")))
