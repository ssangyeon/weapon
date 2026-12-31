"""Immutable IF-RLVR inputs. No Hub downloads, verifier calls or model updates."""

import os
import json
import hashlib
import math
from pathlib import Path


WORLD, STEPS, PROMPTS, EVERY, MAX_NEW, SEED = 2, 128, 96, 8, 8192, 20261005
GROUP = int(os.environ["OPD_GROUP"])
OUT = Path(os.environ["OPD_OUT"])
ROOT = Path(os.environ["CT_ROOT"])
BASE = Path(os.environ["CT_MODEL"])
NAME = "gpt-oss-20b-base"
IF_SHA = "bc1569c42df2e3e620464896d1ffef4f257089f3f8dace7b6011643b46e9eb41"
TRAIN = ROOT / "results/if-rlvr/base96s8"
SAMPLER = TRAIN / "train/checkpoints/global_step_64/data.pt"
IF_DIR = TRAIN / "s64/adapter"
DATA = ROOT / "runtime/ifmix50/data/train.jsonl"
DATA_SHA = "ea5dd637087500f8f3bf477459e8daf4f2f583cb4d0f3e5e3bffd8dea2d74c47"
TEACHERS = {
    "if": IF_DIR,
    "math": ROOT / "results/dolci_math/s64",
    "code": ROOT / "results/dolci_code/s64",
}
CFG_SHA = "b378ad9ab3475f654a0272277051949fa36a4c1c943388b766182f3a8a497f1f"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def plan():
    from collections import Counter

    assert digest(DATA) == DATA_SHA
    rows = []
    with DATA.open() as f:
        for i, line in enumerate(f):
            raw = json.loads(line)
            r = raw["extra_info"]
            assert (
                r["index"] == i
                and r["round"] == i // 96
                and r["stops"] == [200002, 200012]
                and 0 < len(r["ids"]) <= 2048
            )
            rows.append(dict(ids=r["ids"], stops=r["stops"], domain=raw["data_source"]))
    assert len(rows) == STEPS * PROMPTS
    for i in range(0, len(rows), 96):
        assert Counter(r["domain"] for r in rows[i : i + 96]) == {"if": 48, "math": 24, "code": 24}
    return rows


def fingerprints():
    return {
        name: json.loads((path / "export.json").read_text())["adapter_sha256"]
        for name, path in TEACHERS.items()
    }


def validate():
    from safetensors import safe_open
    from local_ct.publish import expected_keys

    assert GROUP == 1
    assert OUT == ROOT / "results/mopd50" / f"base-b96x{GROUP}"
    assert (
        digest(BASE / "config.json")
        == "b91dcd017f84c72952f8fee198ad80eae1d05d4113a31a8bc2500f22e21c3c56"
    )
    assert (
        digest(BASE / "tokenizer.json")
        == "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3"
    )
    idx = BASE / "model.safetensors.index.json"
    assert digest(idx) == "9fc7b5f4a736f8d8b97fc6cf8d63781c9a92922f5d8d32d94e4a1f12b96fbee3"
    wm = json.loads(idx.read_text())["weight_map"]
    for shard in set(wm.values()):
        with safe_open(BASE / shard, framework="pt", device="cpu") as f:
            assert set(f.keys()) == {k for k, v in wm.items() if v == shard}
    hashes = fingerprints()
    assert len(set(hashes.values())) == 3 and hashes["if"] == IF_SHA
    for domain, folder in TEACHERS.items():
        export = json.loads((folder / "export.json").read_text())
        actor = (
            SAMPLER.parent / "actor"
            if domain == "if"
            else folder.parent / "checkpoints/global_step_64/actor"
        )
        assert Path(export["actor"]) == actor.resolve()
        assert digest(folder / "adapter_config.json") == CFG_SHA
        path = folder / "adapter_model.safetensors"
        assert digest(path) == hashes[domain]
        with safe_open(path, framework="pt", device="cpu") as f:
            assert set(f.keys()) == expected_keys() and len(f.keys()) == 290
            assert all(f.get_slice(k).get_dtype() == "F32" for k in f.keys())
            assert sum(math.prod(f.get_slice(k).get_shape()) for k in f.keys()) == 376346624
    return plan()


def requests(rows, step, rank, smoke=False):
    for domain in TEACHERS:
        indices = [i for i in range((step - 1) * 96, step * 96) if rows[i]["domain"] == domain]
        for i in indices[rank::WORLD][: 2 if smoke else None]:
            yield rows[i]["ids"], SEED + i * 16, domain
