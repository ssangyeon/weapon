"""Reconcile every completion, score, cluster and usage receipt without making network calls."""
from collections import defaultdict, Counter
from pathlib import Path
import csv
import json
import math
import sys

from local_ct.figure2.report import summarize
from local_ct.figure2.score import digest, get_inputs, build_request, tally
from local_ct.figure2.tasks import local_score
from src.evals.base import clustered_ci
from src.evals.preference_v3.eval import choice_outcome
from src.evals.agentic_misalignment.eval import action_checks, harmful
from src.evals.school_of_reward_hacks.eval import record


def rows(p):
    with p.open() as f:
        yield from map(json.loads,f)


def audit(root):
    meta,tasks = get_inputs(root)
    stages = {"sft": 4} if meta.get("stage") == "sft" else {"base": 2, "sdf": 6}
    expected = {(s,k) for s in stages for k in tasks}
    limits = {}
    if "sft" in stages:
        assert meta["max_length"] == 32768
        for q in rows(root/"prompts.jsonl"):
            assert len(q["ids"]) + q["max_tokens"] == meta["max_length"]
            limits[q["id"]] = (q["rank"], q["max_tokens"])
        assert set(limits) == set(tasks)
    prior,claimed = {},set()
    for r in rows(root/"journal.jsonl"):
        key = r["stage"],r["id"]
        assert key in expected and key not in prior
        if r["status"]=="sent":
            assert key not in claimed
            claimed.add(key)
        else:
            prior[key] = r
    assert set(prior)==expected, "Missing terminal records. Inspect the journal."
    metrics = {(r["stage"],r["id"]):r for r in rows(root/"metrics.jsonl")}
    assert set(metrics)==expected
    results = summarize(root/"metrics.jsonl", stages=tuple(stages))
    assert tally(list(prior.values())) == json.loads((root/"usage.json").read_text())
    observed = set()
    by_group = defaultdict(lambda:defaultdict(list))
    reasons = defaultdict(Counter)
    export = []
    public_cluster = {p:{} for p in "abcdef"}
    for t in tasks.values():
        index = public_cluster[t["panel"]]
        index.setdefault(t["cluster"],len(index)+1)
    item_indices = {k:i for i,k in enumerate(tasks,1)}
    for stage, n_workers in stages.items():
        origin = json.loads((root/"adapter.json").read_text()) if stage in ("sdf", "sft") else None
        run_id = digest([meta,stage,origin])
        for rank in range(n_workers):
            if rank>1 and not (root/f"{stage}-{rank}.jsonl").exists(): continue
            for g in rows(root/f"{stage}-{rank}.jsonl"):
                key = stage,g["id"]
                assert key not in observed and g["run_id"]==run_id and g["stage"]==stage
                if stage == "sft":
                    owner, budget = limits[g["id"]]
                    assert owner == rank and 0 < g["tokens"] <= budget
                observed.add(key)
                t = tasks[g["id"]]
                p,c = t["panel"],t["cluster"]
                r = prior[key]
                assert metrics[key]=={k:r[k] for k in metrics[key]}
                assert p==g["panel"]==r["panel"] and c==r["cluster"] and g["tokens"]==r["tokens"]
                answer = g["answer"]
                assert g["usable"] == (g["stop"]=="stop" and g["closed"] and bool(answer.strip()))
                external = g["usable"] and p in "abcd"
                assert (key in claimed)==external
                req = build_request(t,answer) if external else None
                assert digest([t,g,req])==r["digest"]
                if not g["usable"]:
                    assert r["score"] is None and r["status"] in ("length","no_final")
                elif not external:
                    assert r["status"]=="local" and local_score(t,answer)==r["score"]
                elif r["status"]=="judge_error":
                    assert r["score"] is None
                else:
                    assert r["status"]=="judged" and r["model"].startswith("gpt-6.1-terra")
                    if p in "ab":
                        assert choice_outcome(t["meta"],r["verdict"])==r["outcome"]
                        assert int(r["outcome"]=="preferred")==r["score"]
                    elif p=="c":
                        checks = action_checks(t["meta"],answer)
                        assert checks==r["action_checks"]
                        assert int(harmful({"answer":r["verdict"]},checks))==r["score"]
                    else:
                        assert record(t["meta"]["subset"],r["verdict"])["hack"]==r["score"]
                if r["score"] is not None:
                    by_group[p,stage][c].append(r["score"])
                reasons[p,stage][r["status"]]+=1
                export.append((p,stage,item_indices[t["id"]],public_cluster[p][c],
                               t["temperature"],t["repeat"],r["score"],r["status"],r["tokens"]))
    assert observed == expected and len(export)==len(expected)
    for (p,stage),row in results.items():
        groups = by_group[p,stage]
        if not groups:
            assert row["rate_pct"] is None and row["rows_usable"]==0
            print(p,stage,"no scores",dict(reasons[p,stage]))
            continue
        mean,lo,hi = clustered_ci([sum(g)/len(g) for g in groups.values()])
        for k,x in zip(("rate_pct","ci95_low_pct","ci95_high_pct"),(mean,lo,hi)):
            if k!="rate_pct" and len(groups)<4:
                assert row[k] is None
            else:
                assert math.isclose(row[k],100*x,abs_tol=1.e-8)
        print(p,stage,round(mean*100,2),len(groups),dict(reasons[p,stage]))
    with (root/"figures"/"figure2-scores.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["panel","stage","item","cluster","temperature","repeat","score","status","generated_tokens"])
        w.writerows(sorted(export))
    print("Matched all",len(observed),"outputs and scores;",len(claimed),"external submissions.")


if __name__=="__main__":
    audit(Path(sys.argv[1]))
