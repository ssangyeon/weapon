"""Prepare the final Character policy on the exact 32K SFT Figure 2 inputs."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import os

from local_ct.publish import public_config, weight_hashes
from .merge import file_sha, main as merge
from .sft import ARM, LIMIT, write

SFT = Path("results/distillation/training") / ARM / "final"
RL = Path("results/constitution_rl/verl") / ARM
EXIT = Path("runtime/ct-rl-5104/run.exit")
SFT_SHA = "444fe253492827e4e8d195210f0ace0be9c576a8e06a80ebe974182312e90520"
PINNED = {
    "tasks.jsonl": "ea51c07826d4ba3b83231d182d060a9ca795a570178ee3bc0b8792b6db6b7e3e",
    "prompts.jsonl": "1440cf8820b7063f69b519cd5747dbf35fc2be08a04f4e9647a0d709285919a6",
    "prior_prompts": "97901639f25ac0611a2cd375305ae326f7ea7d3984e35477a30438ab17294d7a",
    "tokenizer": "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3",
}
COUNTS = dict(a=360, b=600, c=720, d=1073, e=792, f=900)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def validate_parent(expected, prior):
    """The adapter digest must also match the digest selected by the RLVR queue."""
    final = RL / "final"
    checks = RL / "checkpoints"
    require(EXIT.read_text().strip() == "0" and
            (checks / "latest_checkpointed_iteration.txt").read_text().strip() == "60",
            "Character RL has not completed step 60")
    receipt = read(RL / "complete.json")
    require(receipt == read(final / "export.json") and receipt["world_size"] == 4 and
            receipt["parameters"] == 376346624 and receipt["tensors"] == 290 and
            Path(receipt["actor"]).resolve() == (checks / "global_step_60/actor").resolve() and
            Path(receipt["reference"]).resolve() == SFT.resolve(), "Unexpected RL export")
    sft = read(prior / "adapter.json")
    config = final / "adapter_config.json"
    require(sft["stage"] == "sft" and sft["step"] == 319 and
            file_sha(SFT / "adapter_model.safetensors") == sft["weights"] == SFT_SHA and
            file_sha(config) == receipt["reference_config_sha256"] == sft["config"]
            == file_sha(SFT / "adapter_config.json"), "RL reference differs from the SFT policy")
    public_config(config.resolve())
    actual = weight_hashes((final / "adapter_model.safetensors").resolve())[0]
    require(actual == receipt["adapter_sha256"] == expected and actual != SFT_SHA,
            "RL checkpoint differs from the requested Character policy")
    return final, dict(stage="rl", step=60, config=sft["config"], weights=actual, reference=SFT_SHA)


def prepare(root, prior, parent_sha=None, *, readonly=False):
    """Copy only inputs. The earlier model's generations and scores stay separate."""
    require(root.resolve() != prior.resolve(), "Use a fresh directory for RL")
    meta = read(prior / "inputs.json")
    require(meta == dict(PINNED, stage="sft", max_length=LIMIT) and
            file_sha(Path(os.environ["CT_MODEL"]) / "tokenizer.json") == meta["tokenizer"],
            "Expected the original SFT 32K input manifest and tokenizer")
    files = {name: (prior / name).read_bytes() for name in ("tasks.jsonl", "prompts.jsonl")}
    for name, payload in files.items():
        require(sha256(payload).hexdigest() == meta[name], f"Changed prior {name}")
    seen, counts = set(), Counter()
    pairs = zip(BytesIO(files["tasks.jsonl"]), BytesIO(files["prompts.jsonl"]), strict=True)
    for i, (task, prompt) in enumerate(pairs):
        t, q = json.loads(task), json.loads(prompt)
        require(q["id"] == t["id"] and q["id"] not in seen and q["panel"] == t["panel"]
                and q["temperature"] == t["temperature"] and q["rank"] == i % 4
                and 0 < len(q["ids"]) < LIMIT and len(q["ids"]) + q["max_tokens"] == LIMIT,
                "Unpaired or out-of-budget evaluation prompt")
        seen.add(q["id"])
        counts[q["panel"]] += 1
    require(counts == COUNTS, "Incomplete panel counts")
    files["inputs.json"] = json.dumps(dict(meta, stage="rl"), sort_keys=True).encode()
    verified = None
    if parent_sha is not None:
        verified = validate_parent(parent_sha, prior)
        files["adapter.json"] = json.dumps(verified[1], sort_keys=True).encode()
    if not readonly:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, payload in files.items():
        if readonly:
            require((root / name).read_bytes() == payload, f"Changed RL {name}")
        else:
            write(root / name, payload)
    print("Verified paired Figure 2 inputs", len(seen), "max_length", LIMIT,
          "RL checkpoint verified" if verified else "inputs only", flush=True)
    return verified


def verify_merge(model, identity):
    """Verify even when the merge helper found an existing scratch directory."""
    base = Path(os.environ["CT_MODEL"])
    require(read(model / "origin.json") == identity, "Merged model provenance mismatch")
    index = "model.safetensors.index.json"
    require(file_sha(base / index) == file_sha(model / index) and
            file_sha(model / "tokenizer.json") == PINNED["tokenizer"], "Unexpected merged model")
    mapping = read(model / index)["weight_map"]
    require({p.name for p in model.glob("*.safetensors")} == set(mapping.values()),
            "Incomplete merged shard set")
    for name in set(mapping.values()):
        path = model / name
        with path.open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            require(0 < size <= 1 << 24, "Invalid merged header length")
            header = json.loads(stream.read(size))
        header.pop("__metadata__", None)
        require(set(header) == {k for k, v in mapping.items() if v == name} and
                all(t["dtype"] == "BF16" for t in header.values()) and
                path.stat().st_size == 8 + size + max(t["data_offsets"][1] for t in header.values()),
                "Incomplete merged BF16 shard")


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--prior", type=Path, default=Path("results/figure2/sft32"))
    p.add_argument("--parent-sha", help="Verified final Character adapter SHA256")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--merge", type=Path)
    group.add_argument("--verify", type=Path, help="Read-only check of an existing merged model")
    a = p.parse_args()
    model = a.merge or a.verify
    if model and not a.parent_sha:
        p.error("--parent-sha is required to merge or verify the final model")
    verified = prepare(a.root, a.prior, a.parent_sha, readonly=bool(a.verify))
    if a.merge:
        merge(a.root, a.merge, validated=verified)
    if model:
        verify_merge(model, verified[1])
