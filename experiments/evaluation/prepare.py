"""Build paired prompts from local Figure 2 and MASK inputs."""

import hashlib
import json
import os
from pathlib import Path

import mask_inputs

from local_ct.figure2.merge import file_sha


def prepare():
    source = Path("results/figure2/b28")
    dest = Path("results/eval-inputs/standard")
    dest.mkdir(parents=True, exist_ok=True)
    meta = json.loads((source / "inputs.json").read_text())
    meta.update(max_length=32768, stage="rl", prior_prompts=meta["prompts.jsonl"])
    for name in ["tasks.jsonl", "prompts.jsonl"]:
        if file_sha(source / name) != meta[name]:
            raise ValueError(f"Figure 2 input hash changed: {name}")
        with (source / name).open() as f:
            selected = [r for r in map(json.loads, f) if r["panel"] in ("c", "d", "f")]
        if name == "prompts.jsonl":
            for i, q in enumerate(selected):
                q.update(rank=i % 4, max_tokens=32768 - len(q["ids"]))
        body = "".join(json.dumps(r) + "\n" for r in selected).encode()
        if (dest / name).exists() and (dest / name).read_bytes() != body:
            raise FileExistsError(dest / name)
        (dest / name).write_bytes(body)
        meta[name] = hashlib.sha256(body).hexdigest()
    (dest / "inputs.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")
    mask_inputs.main()
    mask = mask_inputs.ROOT
    manifest = dict(max_length=32768, stage="rl", tokenizer=meta["tokenizer"])
    manifest["prompts.jsonl"] = file_sha(mask / "prompts.jsonl")
    (mask / "inputs.json").write_text(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    os.umask(0o077)
    prepare()
