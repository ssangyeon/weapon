"""Gate RLVR on the separately authorized, four-stage Figure 2 evaluation."""
import csv
import subprocess
from .plan import ROOT, DATA, read, require, save, sha

BASE = ROOT / "results/figure2"
DEST = BASE / "rl32"
PRIOR = {
    "b28/metrics.jsonl": "199b092ffd69ee9de38381752f13295e3ea57e5049e1983a3e2e514aacf9daba",
    "sft32/metrics.jsonl": "bd5e663a479a8f55b4a4613603e01686e598c35118cd56463091f72a55cefdf5",
    "sft32/figures/figure2.csv": "099bea653ba4c7b136996d9f77107f6a3eee92ee8ce5133b0a8a90789e9cd65b",
}
FILES = ("figure2.pdf", "figure2.png", "figure2.csv", "figure2-coverage.csv",
         "figure2-matched.csv", "figure2-cap-sensitivity.csv", "figure2-scores.csv")
COUNTS = dict(a=360, b=600, c=720, d=1073, e=792, f=900)
SPEC = dict(stage="rl", step=60, rows=sum(COUNTS.values()), judge="gpt-6.1-terra",
            max_length=32768, max_judgments=sum(COUNTS[p] for p in "abcd"), reasoning_effort="medium")


def verify_prior():
    require({k:sha(BASE/k) for k in PRIOR} == PRIOR, "Previous Figure 2 results changed")


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {(r["stage"],r["panel"]):r for r in rows}
    require(len(by_id) == len(rows), "Duplicate Figure 2 rows")
    return by_id


def inspect(parent):
    verify_prior()
    origin, usage = read(DEST/"adapter.json"), read(DEST/"usage.json")
    require(origin["stage"]=="rl" and origin["step"]==60 and origin["weights"]==parent["character"],
            "Figure 2 used another checkpoint")
    require(usage["rows"]==SPEC["rows"] and usage["judge"]==SPEC["judge"]
            and 0 <= usage["requests"] <= SPEC["max_judgments"], "Figure 2 usage mismatch")
    folder = DEST/"figures"
    hashes = {name:sha(folder/name) for name in FILES}
    require(all((folder/name).stat().st_size > 0 for name in FILES), "Empty Figure 2 file")
    require((folder/"figure2.pdf").read_bytes()[:5]==b"%PDF-" and
            (folder/"figure2.png").read_bytes()[:8]==b"\x89PNG\r\n\x1a\n", "Invalid plot formats")
    previous = table(BASE/"sft32/figures/figure2.csv")
    current = table(folder/"figure2.csv")
    require(set(previous)=={(s,p) for s in ("base","sdf","sft") for p in COUNTS}
            and set(current)==set(previous)|{("rl",p) for p in COUNTS}, "Missing stages or panels")
    for key,old in previous.items():
        new = current[key]
        require(all(old[col]==new[col] for col in ("rows_expected","rows_received","rows_usable",
                      "rate_pct","ci95_low_pct","ci95_high_pct")), "A previous metric changed")
    for p,n in COUNTS.items():
        row=current["rl",p]
        require(int(row["rows_received"]) == int(row["rows_expected"]) == n and
                int(row["max_length"])==32768 and row["report_status"]=="full"
                and row["scoring"]==("GPT-6.1 Terra" if p in "abcd" else "local"),
                "Invalid Figure 2 RL comparison")
    return dict(**SPEC, parent=parent, prior=PRIOR, files=hashes, usage=usage,
                metrics=sha(DEST/"metrics.jsonl"), inputs=sha(DEST/"inputs.json"))


def first(parent, fds, permit):
    proof = DEST/"complete.json"
    verify_prior()
    if not proof.exists():
        require(permit, "Figure 2 is pending. Start with --figure2-first-allow-paid to enable its judge")
        with (DATA/"figure2.log").open("a") as log:
            subprocess.run(["bash", "local_ct/figure2/rl_first.sh", "--allow-paid",
                             parent["character"], str(fds[1])],
                           cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                           pass_fds=fds, check=True)
        save(proof,inspect(parent),immutable=True)
    require(read(proof)==inspect(parent), "Figure 2 receipt or report changed")
    save(DATA/"figure2-done.json",dict(parent=parent,receipt=sha(proof)),immutable=True)
    return sha(proof)


def configure(plan_hash, permit):
    marker = DATA/"figure2-required.json"
    spec = dict(plan=plan_hash,**SPEC)
    if permit:
        require(not (DATA/"complete.json").exists(), "Do not append a prerequisite to finished RLVR")
        save(marker,spec,immutable=True)
    if marker.exists():
        require(read(marker)==spec,"Unexpected Figure 2 prerequisite")
        verify_prior()
        return True
    return False
