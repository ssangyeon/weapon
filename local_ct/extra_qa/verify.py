"""Validate all extra teacher trials against the original bank and two original samples."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ARM = "local_value_grounded"
SEEDS = list(range(20261013, 20261027))
OUT = Path("results/distillation/scripts/s04_generate_answers") / ARM / "round1"


def read(p):
    return json.loads(p.read_text())


def rows(p):
    with p.open() as stream:
        yield from map(json.loads, stream)


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(p, data):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(p)


def verify(home, first):
    out = home / OUT
    bank = home / "questions.jsonl"
    digest = sha(bank)
    cfg = read(out / "config.json")
    prev = read(first.parent / "config.json")
    assert digest == prev["questions_sha256"] == cfg["questions_sha256"]
    assert prev["spec_sha256"][ARM] == cfg["spec_sha256"][ARM]
    assert cfg["backend"] == prev["backend"]
    assert cfg["cli"]["replicate_seeds"] == SEEDS and cfg["cli"]["first_sample_idx"] == 2
    for k in ("constitutions","model","renderer","current_date","temperature","top_p","max_tokens"):
        assert prev["cli"][k] == cfg["cli"][k]
    assert cfg["cli"]["model"] == "openai/gpt-oss-20b"
    assert not set(SEEDS).intersection(prev["cli"]["replicate_seeds"])
    assert sha(first) == read(first.parent / "summary.json")["answers_sha256"]
    qs = {r["question_id"]: r["question"] for r in rows(bank)}
    assert len(qs) == 7494
    original = {}
    for r in rows(first):
        key = (r["question_id"], r["sample_idx"])
        assert key not in original and key[1] in (0,1)
        assert r["question"] == qs[key[0]] and r["seed"] == prev["cli"]["replicate_seeds"][key[1]]
        original[key] = r["prompt_tokens"]
    assert len(original) == len(qs)*2
    summary = read(out / "summary.json")
    source = out / "answers.jsonl"
    assert sha(source) == summary["answers_sha256"]
    seen = set()
    stops = Counter()
    valid = tokens = 0
    for r in rows(source):
        k, i = r["question_id"], r["sample_idx"]
        assert (k,i) not in seen and 2 <= i < 16 and r["seed"] == SEEDS[i-2]
        assert r["question"] == qs[k] and r["questions_sha256"] == digest
        assert r["constitution_sha256"] == cfg["spec_sha256"][ARM] and r["constitution"] == ARM
        assert r["trial_id"] == f"{k}__{ARM}__s{i}" and r["prompt_tokens"] == original[k,0]
        assert r["renderer"] == cfg["cli"]["renderer"] and r["current_date"] == cfg["cli"]["current_date"]
        stops[r["stop_reason"]] += 1
        valid += int(r["structurally_valid"])
        tokens += r["completion_tokens"]
        seen.add((k,i))
    assert len(seen) == 14*len(qs) == summary["n_available"] == summary["n_planned"]
    assert valid == summary["n_structurally_valid"] and tokens == summary["completion_tokens"]
    assert sorted(stops.keys()) in (["stop"],["length","stop"])
    data = dict(questions=len(qs), added=len(seen), original=len(original), valid=valid,
                backend=cfg["backend"], stops=dict(stops), completion_tokens=tokens,
                questions_sha256=digest, answers_sha256=summary["answers_sha256"],seeds=SEEDS)
    save(home / "verified.json",data)
    print("Verified",len(seen),"additional samples,",valid,"structurally valid,",tokens,"completion tokens")


if __name__ == "__main__":
    verify(*map(Path,sys.argv[1:]))

