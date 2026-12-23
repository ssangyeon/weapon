"""Immutable IF-RLVR inputs. No Hub downloads, verifier calls or model updates."""

import os
import json
import hashlib
import math
from pathlib import Path

import torch
from safetensors import safe_open

from schedule import WORLD, STEPS, PROMPTS, EVERY, MAX_NEW, SEED, requests  # noqa: F401

GROUP = int(os.environ["OPD_GROUP"])
OUT = Path(os.environ["OPD_OUT"])
ROOT = Path(os.environ["CT_ROOT"])
BASE = Path(os.environ["CT_MODEL"])
TEACHERS = {
    "original": (
        "base64",
        "adapter",
        "80f0c1888a2e61ba98570c8df717c0338eda45bc6550377054932614e09d12c6",
    ),
    "rerun": (
        "base96s8",
        "s64/adapter",
        "bc1569c42df2e3e620464896d1ffef4f257089f3f8dace7b6011643b46e9eb41",
    ),
}
NAME = os.environ["OPD_TEACHER"]
if NAME == "local":
    TRAIN = Path(os.environ["OPD_RUN_DIR"]).resolve()
    TEACHER = Path(os.environ["OPD_ADAPTER"]).resolve()
    TEACHER_SHA = os.environ["OPD_SHA256"]
else:
    RUN, SUB, TEACHER_SHA = TEACHERS[NAME]
    TRAIN = ROOT / "results/if-rlvr" / RUN
    TEACHER = TRAIN / SUB
DATA = TRAIN / "data/train.jsonl"
SAMPLER = TRAIN / "train/checkpoints/global_step_64/data.pt"
ORDER_SHA = "459126aea110d7e343f71b5f13fce07133d15879381a607c1043a87bd0c1edb1"
DATA_SHA = "202bee12026aeb432150486843e26dabfe6ee07903044009daee7e3b6e7d3633"
CFG_SHA = "b378ad9ab3475f654a0272277051949fa36a4c1c943388b766182f3a8a497f1f"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def plan():
    # The stateful sampler stores the generator state immediately BEFORE its
    # permutation. Recover that permutation from the start, not offset 6144.
    snap = torch.load(SAMPLER, map_location="cpu", weights_only=True)["_snapshot"]
    it = snap["_main_snapshot"]["_sampler_iter_state"]["sampler_iter_state"]
    assert snap["_snapshot_step"] == STEPS and it["yielded"] == PROMPTS * STEPS
    gen = torch.Generator().set_state(it["generator"])
    idx = torch.randperm(94462, generator=gen)[: PROMPTS * STEPS]
    assert hashlib.sha256(idx.numpy().tobytes()).hexdigest() == ORDER_SHA
    chosen = set(idx.tolist())
    picked = {}
    sha = hashlib.sha256()
    with DATA.open("rb") as f:
        for i, line in enumerate(f):
            sha.update(line)
            if i in chosen:
                picked[i] = json.loads(line)["extra_info"]
    assert i + 1 == 94462 and sha.hexdigest() == DATA_SHA
    rows = [picked[j] for j in idx.tolist()]
    assert len({x["index"] for x in rows}) == PROMPTS * STEPS
    stops = rows[0]["stops"]
    assert stops and all(type(i) is int for i in stops)
    assert all(0 < len(r["ids"]) <= 2048 and r["stops"] == stops for r in rows)
    return rows


def validate():
    from local_ct.publish import expected_keys

    assert GROUP in (1, 16)
    assert OUT == ROOT / "results/oss20-ifopd" / f"{NAME}-b96x{GROUP}"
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
    export = json.loads((TEACHER / "export.json").read_text())
    # An archived receipt may carry the export host's absolute path.
    # The step and pinned hashes bind the portable inputs to the original run.
    assert Path(export["actor"]).parts[-3:] == ("checkpoints", "global_step_64", "actor")
    path = TEACHER / "adapter_model.safetensors"
    assert digest(TEACHER / "adapter_config.json") == export["reference_config_sha256"] == CFG_SHA
    assert digest(path) == export["adapter_sha256"] == TEACHER_SHA
    with safe_open(path, framework="pt", device="cpu") as f:
        assert set(f.keys()) == expected_keys() and len(f.keys()) == 290
        assert all(f.get_slice(k).get_dtype() == "F32" for k in f.keys())
        assert sum(math.prod(f.get_slice(k).get_shape()) for k in f.keys()) == 376346624
    rows = plan()
    print(
        "PASS",
        NAME,
        "frozen teacher",
        TEACHER_SHA,
        "IF prompts",
        len(rows),
        "max prompt",
        max(len(r["ids"]) for r in rows),
        "rollouts/step",
        GROUP * PROMPTS,
    )
    return rows
