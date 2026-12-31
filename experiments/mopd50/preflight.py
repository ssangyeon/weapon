from recipe import ROOT, plan, requests, IF_DIR, IF_SHA, digest, STEPS
from collections import Counter
import json
import gzip
from train import test

test()
assert digest(IF_DIR / "adapter_model.safetensors") == IF_SHA
rows = plan()
for step in range(1, STEPS + 1):
    for rank in range(2):
        assert Counter(r[2] for r in requests(rows, step, rank)) == {
            "if": 24,
            "math": 12,
            "code": 12,
        }
        assert Counter(r[2] for r in requests(rows, step, rank, True)) == {
            "if": 2,
            "math": 2,
            "code": 2,
        }
    assert len({s for r in range(2) for _, s, _ in requests(rows, step, r)}) == 96


def load(d):
    p = ROOT / "runtime" / d / "data"
    bank = json.loads(gzip.decompress((p / "tests.json.gz").read_bytes()))
    return [
        (
            row["data_source"],
            row["extra_info"]["ids"],
            bank[str(i)] if row["data_source"] == "code" else row["reward_model"]["ground_truth"],
        )
        for i, row in enumerate(map(json.loads, (p / "train.jsonl").open()))
    ]


mixed = load("ifmix50")
for domain in ("math", "code"):
    spec = load("dolci_" + domain)
    assert len(spec) == 6144 and len(set(tuple(i[1]) for i in spec)) == 6144
    assert spec[:3072] == [s for s in mixed if s[0] == domain]
print("PASS matched domains, 6144 unique per specialist, 128 steps of 48/24/24")
