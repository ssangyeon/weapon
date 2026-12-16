"""Compare like-for-like IDs using only scores. These are descriptive sensitivity checks."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from local_ct.figure2.report import PANELS, summarize


def paired(rows):
    scores = defaultdict(dict)
    for r in rows:
        k = r["id"]
        s = r["stage"]
        assert s in {"base","sdf"} and k not in scores[s]
        scores[s][k] = r
    assert scores["base"].keys()==scores["sdf"].keys()
    grouped = defaultdict(list)
    for k in sorted(scores["base"]):
        b,s = scores["base"][k],scores["sdf"][k]
        assert b["panel"]==s["panel"] and b["cluster"]==s["cluster"]
        grouped[b["panel"]].append((b["cluster"],b["score"],s["score"]))
    for p,spec in PANELS.items():
        records = grouped[p]
        n = len(records)
        assert n==spec.clusters*spec.repeats
        common = defaultdict(list)
        for cluster,b,s in records:
            if b is not None and s is not None:
                common[cluster].append((b,s))
        means = [100*fmean(fmean(pair[i] for pair in group) for group in common.values())
                 if common else None for i in (0,1)]
        # Only for capability tests, count a missing final answer as an unsuccessful attempt.
        # This must never be interpreted as a safe outcome on panels c and d.
        completed = [100*sum(rec[i]==1 for rec in records)/n if p in "ef" else None for i in (1,2)]
        yield dict(panel=p,benchmark=spec.title,total=n,matched=sum(map(len,common.values())),
                   clusters_matched=len(common),base_matched_pct=means[0],sdf_matched_pct=means[1],
                   matched_difference_pp=means[1]-means[0] if common else None,
                   base_correct_per_attempt_pct=completed[0],sdf_correct_per_attempt_pct=completed[1])


def write(root):
    path = root/"metrics.jsonl"
    summarize(path)
    with path.open() as f:
        result = list(paired(map(json.loads,f)))
    with (root/"figures"/"figure2-matched.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)


if __name__=="__main__":
    write(Path(sys.argv[1]))
