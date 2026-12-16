"""Reuse the complete Base/SDF question set with a 32K total context for SFT."""
import argparse
import json
from pathlib import Path
from .merge import file_sha, main as merge

ARM = "local_value_grounded"
LIMIT = 32768


def write(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise RuntimeError(f"Conflicting evaluation artifact: {path.name}")
        return
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(data)
    tmp.replace(path)


def prepare(root, prior):
    adapter = Path("results/distillation/training") / ARM / "final"
    receipt = json.loads((adapter.parent / "resume_meta.json").read_text())
    info = receipt["info"]
    assert receipt["done"] == info["steps"] == 319 and info["stage"] == "sft" and not info["smoke"]
    assert info["arm"] == ARM and info["samples"] == 5104 and info["batch_size"] == 16
    assert info["trained"] == 5551524 and Path(receipt["state_path"]).resolve() == adapter.resolve()
    assert receipt["init"] == f"results/documents/training/{ARM}/final"
    origin = dict(stage="sft", step=319, plan=info["arrays_sha256"],
                  weights=file_sha(adapter / "adapter_model.safetensors"),
                  config=file_sha(adapter / "adapter_config.json"))
    assert origin["weights"] == "444fe253492827e4e8d195210f0ace0be9c576a8e06a80ebe974182312e90520"
    meta = json.loads((prior / "inputs.json").read_text())
    for name in ("tasks.jsonl", "prompts.jsonl"):
        assert meta[name] == file_sha(prior / name)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    write(root / "tasks.jsonl", (prior / "tasks.jsonl").read_bytes())
    prompts = list(map(json.loads, (prior / "prompts.jsonl").read_bytes().splitlines()))
    tasks = list(map(json.loads, (prior / "tasks.jsonl").read_bytes().splitlines()))
    assert len(prompts) == len(tasks) == len({q["id"] for q in prompts}) == 4445
    for i, (q, t) in enumerate(zip(prompts, tasks, strict=True)):
        assert (q["id"], q["panel"]) == (t["id"], t["panel"])
        assert 0 < len(q["ids"]) < LIMIT
        q.update(max_tokens=LIMIT-len(q["ids"]), rank=i % 4)
    write(root / "prompts.jsonl", "".join(json.dumps(q) + "\n" for q in prompts).encode())
    meta.update(stage="sft", max_length=LIMIT, prior_prompts=meta["prompts.jsonl"])
    meta["prompts.jsonl"] = file_sha(root / "prompts.jsonl")
    write(root / "adapter.json", json.dumps(origin, sort_keys=True).encode())
    write(root / "inputs.json", json.dumps(meta, sort_keys=True).encode())
    print("Verified SFT final and 4445 paired prompts, max_length", LIMIT, flush=True)
    return adapter, origin


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--prior", type=Path, default=Path("results/figure2/b28"))
    p.add_argument("--merge", type=Path)
    a = p.parse_args()
    verified = prepare(a.root, a.prior)
    if a.merge:
        merge(a.root, a.merge, validated=verified)
