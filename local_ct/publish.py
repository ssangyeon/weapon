"""Append completed local_ct SDF/SFT PEFT adapters to sangyon/weapon.

From the checkout: python -m local_ct.publish --arm local_value_grounded --stage sdf
Add --upload to publish using HF_TOKEN or Hugging Face's standard local login.
Without --upload this is a local scan, with no Hub calls or login.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path

REPO = "sangyon/weapon"
ENDPOINT = "https://huggingface.co"
BASE = "openai/gpt-oss-20b"
ARMS = ("local_value_grounded", "local_assigned", "assigned_rules", "value_grounded_rules")
STAGES = {"sdf": "documents", "sft": "distillation"}
MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "lm_head"]
PARAMETERS = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
WEIGHTS = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
MANIFEST = "manifest.json"


def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def checked_file(path):
    if path.resolve() != path or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("Expected a regular, unlinked checkpoint file in the training directory")
    return path


def scan(arm, stage, checkpoint=None):
    """Only trust trainer receipts atomically published after a successful save."""
    if arm not in ARMS or stage not in STAGES:
        raise ValueError("Invalid training arm or stage")
    root = Path.cwd().resolve() / "results" / STAGES[stage] / "training" / arm
    if root.resolve() != root:
        raise ValueError("Symlinked training directories are not supported")
    found = []
    previous = None
    for name, final in (("latest.json", False), ("resume_meta.json", True)):
        path = root / name
        if not path.exists():
            continue
        receipt = json.loads(checked_file(path).read_text())
        info, done = receipt["info"], receipt["done"]
        total = info["steps"]
        if (info.get("smoke") is not False or info["arm"] != arm or info["stage"] != stage
                or type(done) is not int or type(total) is not int or not 0 < done <= total
                or (done == total) != final or (previous is not None and previous != info)):
            raise ValueError("Training receipt does not describe a completed production checkpoint")
        previous = info
        if final:
            if any(receipt[key] != str(root / "final") for key in ("sampler_path", "state_path")):
                raise ValueError("Final adapter location differs from the training receipt")
            found.append((root / "final", done))
        else:
            # The only recoverable steps are complete directories up to the last durable receipt.
            steps = {done}
            for p in root.glob("step-*"):
                match = re.fullmatch(r"step-([1-9][0-9]*)", p.name)
                if match and int(match[1]) <= done:
                    steps.add(int(match[1]))
            found.extend((root / f"step-{n}", n) for n in sorted(steps))
    if checkpoint:
        found = [(p, n) for p, n in found if p.name == checkpoint]
        if not found:
            raise ValueError("Requested checkpoint has no matching completion receipt")
    return found


def public_config(path):
    """Rebuild only the known PEFT settings. Never copy local model paths or arbitrary fields."""
    src = json.loads(checked_file(path).read_text())
    if (src.get("peft_type") != "LORA" or src.get("task_type") != "CAUSAL_LM"
            or src.get("r") != 32 or src.get("lora_alpha") != 32 or src.get("lora_dropout") != 0
            or src.get("bias") != "none" or sorted(src["target_modules"]) != sorted(MODULES)
            or src.get("target_parameters") != PARAMETERS
            or any(src.get(k) for k in ("rank_pattern", "alpha_pattern", "modules_to_save",
                                        "use_rslora", "use_dora", "fan_in_fan_out", "lora_bias"))):
        raise ValueError("Unexpected adapter config for the GPT-OSS character trainer")
    return encode(dict(base_model_name_or_path=BASE, peft_type="LORA", task_type="CAUSAL_LM",
                       inference_mode=True, r=32, lora_alpha=32, lora_dropout=0.0, bias="none",
                       target_modules=MODULES, target_parameters=PARAMETERS))


def expected_keys():
    targets = ["lm_head"]
    for i in range(24):
        prefix = f"model.layers.{i}."
        targets += [prefix + "self_attn." + m for m in MODULES[:-1]]
        targets += [prefix + "mlp.experts", prefix + "mlp.experts.base_layer"]
    return {f"base_model.model.{target}.lora_{kind}.weight" for target in targets for kind in "AB"}


def weight_hashes(path):
    """Reject arbitrary metadata, base weights and incomplete saves before any upload."""
    size = checked_file(path).stat().st_size
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if not 0 < n <= 1 << 20:
            raise ValueError("Invalid safetensors header length")
        header = json.loads(f.read(n))
        if header.pop("__metadata__", None) != {"format": "pt"} or set(header) != expected_keys():
            raise ValueError("Expected only the 290 GPT-OSS PEFT LoRA tensors")
        end = 0
        for t in sorted(header.values(), key=lambda t: t["data_offsets"][0]):
            start, stop = t["data_offsets"]
            width = {"F32": 4, "BF16": 2, "F16": 2}.get(t["dtype"])
            if (set(t) != {"shape", "dtype", "data_offsets"} or width is None
                    or not t["shape"] or any(type(v) is not int or v <= 0 for v in t["shape"])
                    or start != end or stop != start + width * math.prod(t["shape"])):
                raise ValueError("Invalid LoRA tensor record")
            end = stop
        if 8 + n + end != size:
            raise ValueError("Incomplete or trailing adapter data")
        f.seek(0)
        h = hashlib.sha256()
        git = hashlib.sha1(f"blob {size}\0".encode())
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
            git.update(chunk)
    return h.hexdigest(), git.hexdigest()


def hashes(data):
    return hashlib.sha256(data).hexdigest(), hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def bundle(arm, stage, folder, done):
    config = public_config(folder / CONFIG)
    weight = folder / WEIGHTS
    digests = {WEIGHTS: weight_hashes(weight), CONFIG: hashes(config)}
    manifest = encode(dict(schema_version=1, arm=arm, stage=stage, step=done, base_model=BASE,
                           base_weights="BF16 dequantized from MXFP4", checkpoint=folder.name,
                           sha256={k: v[0] for k, v in digests.items()}))
    digests[MANIFEST] = hashes(manifest)
    return {WEIGHTS: str(weight), CONFIG: config, MANIFEST: manifest}, digests


def remote_state(api, prefix, digests):
    info = api.model_info(repo_id=REPO, revision="main", files_metadata=True, token=True)
    if info.id != REPO or not info.sha or info.siblings is None:
        raise RuntimeError("The expected existing Hub repository or main commit was unavailable")
    entries = {s.rfilename.removeprefix(prefix): s for s in info.siblings if s.rfilename.startswith(prefix)}
    if not entries:
        return info.sha, False
    if entries.keys() != digests.keys():
        raise FileExistsError("Remote checkpoint directory is already occupied")
    for name, (sha256, git_id) in digests.items():
        s = entries[name]
        if s.lfs:
            remote = s.lfs["sha256"] if isinstance(s.lfs, dict) else s.lfs.sha256
            equal = remote == sha256
        else:
            equal = s.blob_id == git_id
        if not equal:
            raise FileExistsError("Remote checkpoint already exists with different content")
    return info.sha, True


def push(api, operation, prefix, files, digests):
    head, same = remote_state(api, prefix, digests)
    if same:
        return "unchanged"
    # The branch tip is a precondition. A concurrent writer cannot be overwritten.
    api.create_commit(repo_id=REPO, repo_type="model", revision="main", parent_commit=head, token=True,
                      commit_message=f"Publish {prefix.rstrip('/')}",
                      operations=[operation(path_in_repo=prefix + k, path_or_fileobj=v) for k, v in files.items()])
    if not remote_state(api, prefix, digests)[1]:
        raise RuntimeError("Hub commit could not be verified")
    return "uploaded"


def hub():
    if os.environ.get("HF_ENDPOINT", ENDPOINT).rstrip("/") != ENDPOINT:
        raise ValueError("Only the official Hugging Face endpoint is supported")
    from huggingface_hub import CommitOperationAdd, HfApi
    return HfApi(endpoint=ENDPOINT, token=True), CommitOperationAdd


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--arm", choices=ARMS, default=os.getenv("CT_ARM", ARMS[0]))
    p.add_argument("--stage", choices=(*STAGES, "all"), default="all")
    p.add_argument("--checkpoint", help="only this committed checkpoint, e.g. step-32 or final")
    p.add_argument("--upload", action="store_true", help=f"publish to the existing {REPO} model repo")
    a = p.parse_args(argv)
    if a.checkpoint and a.stage == "all":
        p.error("--checkpoint requires --stage sdf or --stage sft")
    client = None
    count = 0
    for stage in STAGES if a.stage == "all" else (a.stage,):
        for folder, done in scan(a.arm, stage, a.checkpoint):
            prefix = f"checkpoints/{a.arm}/{stage}/{folder.name}/"
            files, digests = bundle(a.arm, stage, folder, done)
            status = "offline"
            if a.upload:
                client = client or hub()
                status = push(*client, prefix, files, digests)
            print(status, REPO, prefix, digests[WEIGHTS][0], flush=True)
            count += 1
    if count == 0:
        print("No completed production checkpoints found.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Do not include request details, paths or credentials in training logs.
        msg = str(exc) if type(exc) is FileExistsError and exc.errno is None else type(exc).__name__
        raise SystemExit(f"Checkpoint publication failed ({msg}). Verify receipts, Hub login and write access.") from None
