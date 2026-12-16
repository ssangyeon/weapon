"""Export trusted veRL FSDP2 LoRA-only shards to a fresh PEFT directory, on CPU.

Run under the same PyTorch version as the trainer. No model, optimizer, process
group or remote code is loaded. Only standard one-axis FSDP sharding is supported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.distributed.tensor import DTensor, Replicate, Shard


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def keys_of(state, expected):
    if not isinstance(state, dict) or not state:
        raise ValueError("Expected a nonempty LoRA-only state dict")
    output = {}
    for key, value in state.items():
        # Remove only known training wrappers and PEFT's active adapter name.
        # Keep nested .base_layer. paths for the GPT-OSS MoE parameter adapters.
        clean = ".".join(k for k in key.split(".") if k not in {"_fsdp_wrapped_module", "_orig_mod"})
        clean = clean.removeprefix("module.")
        clean = re.sub(r"(\.lora_[AB])\.default\.weight$", r"\1.weight", clean)
        if clean not in expected or clean in output:
            raise ValueError(f"Unexpected or duplicate parameter {key}")
        if not isinstance(value, torch.Tensor) or not value.is_floating_point():
            raise ValueError(f"Expected floating-point tensor for {key}")
        output[clean] = value
    if missing := expected.keys() - output.keys():
        raise ValueError(f"Missing {len(missing)} LoRA parameters, including {min(missing)}")
    return output


def same(tensors, key):
    first = tensors[0]
    if any(t.dtype != first.dtype or not torch.equal(t, first) for t in tensors[1:]):
        raise ValueError(f"{key}: replicated tensors differ between ranks")
    return first


def merge(key, parts, shape):
    first = parts[0]
    if any(type(t) is not type(first) or t.dtype != first.dtype for t in parts):
        raise ValueError(f"{key}: inconsistent rank tensor types")
    if type(first) is torch.Tensor:
        merged = same(parts, key)
    elif isinstance(first, DTensor):
        placements = tuple(first.placements)
        mesh = first.device_mesh.mesh
        if len(placements) != mesh.ndim or sorted(mesh.flatten().tolist()) != list(range(len(parts))):
            raise ValueError(f"{key}: malformed device mesh")
        axes = [i for i, p in enumerate(placements) if type(p) is Shard]
        if len(axes) > 1 or any(type(p) not in (Shard, Replicate) for p in placements):
            raise ValueError(f"{key}: unsupported placements {placements}")
        local = []
        for tensor in parts:
            if (tuple(tensor.shape) != shape or tuple(tensor.placements) != placements
                    or not torch.equal(tensor.device_mesh.mesh, mesh)):
                raise ValueError(f"{key}: inconsistent global shape, mesh or placement")
            local.append(tensor._local_tensor)
        if not axes:
            merged = same(local, key)
        else:
            axis = axes[0]
            dim = placements[axis].dim
            if not 0 <= dim < len(shape):
                raise ValueError(f"{key}: invalid shard dimension {dim}")
            # A mesh may include a replication dimension. Rank IDs in mesh order
            # determine concatenation order, regardless of the checkpoint filenames.
            rows = mesh.movedim(axis, 0).reshape(mesh.size(axis), -1).tolist()
            chunks = [same([local[r] for r in ranks], key) for ranks in rows]
            width = (shape[dim] + len(rows) - 1) // len(rows)
            for i, chunk in enumerate(chunks):
                want = list(shape)
                want[dim] = max(0, min(width, shape[dim] - i * width))
                if list(chunk.shape) != want:
                    raise ValueError(f"{key}: shard {i} has shape {tuple(chunk.shape)}, expected {want}")
            merged = torch.cat(chunks, dim=dim)
    else:
        raise ValueError(f"{key}: unsupported tensor type {type(first)}")
    if tuple(merged.shape) != shape:
        raise ValueError(f"{key}: shape {tuple(merged.shape)} does not match SFT {shape}")
    if not torch.isfinite(merged).all().item():
        raise ValueError(f"{key}: non-finite LoRA weights")
    return merged.detach().contiguous()


def shard_files(actor):
    files = list(actor.glob("model_world_size_*_rank_*.pt"))
    if not files:
        raise FileNotFoundError(f"No veRL actor model shards in {actor}")
    world = len(files)
    ordered = [actor / f"model_world_size_{world}_rank_{rank}.pt" for rank in range(world)]
    if set(files) != set(ordered):
        raise ValueError("Missing rank, duplicate world sizes or unexpected shard names")
    config = actor / "fsdp_config.json"
    if config.exists() and json.loads(config.read_text())["world_size"] != world:
        raise ValueError("FSDP checkpoint world size mismatch")
    return ordered


def export(actor: Path, reference: Path, out: Path):
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new adapter directory. Refusing to overwrite {out}")
    config = reference / "adapter_config.json"
    ref = reference / "adapter_model.safetensors"
    if json.loads(config.read_text()).get("peft_type") != "LORA":
        raise ValueError("Expected the original PEFT SFT LoRA config")
    with safe_open(ref, framework="pt", device="cpu") as f:
        expected = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
    if not expected or any(not re.search(r"\.lora_[AB]\.weight$", k) for k in expected):
        raise ValueError("Reference must contain only LoRA A/B tensors")
    files = shard_files(actor)
    # Importing torch.distributed.tensor registers PyTorch's standard DTensor
    # types for restricted loading. Do not fall back to unrestricted pickle.
    states = [keys_of(torch.load(p, weights_only=True, map_location="cpu", mmap=True), expected) for p in files]
    weights = {k: merge(k, [state.pop(k) for state in states], shape) for k, shape in expected.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".peft-") as staging:
        tmp = Path(staging)
        shutil.copyfile(config, tmp / config.name)
        saved = tmp / ref.name
        save_file(weights, str(saved), metadata={"format": "pt"})
        with safe_open(saved, framework="pt", device="cpu") as f:
            if set(f.keys()) != set(expected):
                raise ValueError("Exported key set changed")
            for name, value in weights.items():
                actual = f.get_tensor(name)
                if actual.dtype != value.dtype or not torch.equal(actual, value):
                    raise ValueError(f"Export verification failed for {name}")
        report = {"actor": str(actor.resolve()), "world_size": len(files), "reference": str(reference.resolve()),
                  "reference_config_sha256": digest(config), "adapter_sha256": digest(saved),
                  "tensors": len(weights), "parameters": sum(x.numel() for x in weights.values())}
        (tmp / "export.json").write_text(json.dumps(report, indent=2) + "\n")
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        tmp.rename(out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("actor", "reference", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
