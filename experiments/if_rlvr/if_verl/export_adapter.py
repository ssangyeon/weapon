"""Export one trusted B96 veRL checkpoint without a reference adapter or any GPU."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from local_ct.publish import BASE, MODULES, PARAMETERS, encode, expected_keys


def schema():
    # Input dimension, effective LoRA rank, output dimension. The two
    # parameter adapters concatenate 32 expert-specific rank-32 factors.
    shapes = {}

    def add(name, dim_in, rank, dim_out):
        prefix = f"base_model.model.{name}"
        shapes[prefix + ".lora_A.weight"] = (rank, dim_in)
        shapes[prefix + ".lora_B.weight"] = (dim_out, rank)

    add("lm_head", 2880, 32, 201088)
    for layer in range(24):
        prefix = f"model.layers.{layer}."
        add(prefix + "self_attn.q_proj", 2880, 32, 4096)
        add(prefix + "self_attn.k_proj", 2880, 32, 512)
        add(prefix + "self_attn.v_proj", 2880, 32, 512)
        add(prefix + "self_attn.o_proj", 4096, 32, 2880)
        add(prefix + "mlp.experts.base_layer", 2880, 1024, 5760)
        add(prefix + "mlp.experts", 2880, 1024, 2880)
    if shapes.keys() != expected_keys():
        raise ValueError("Unexpected GPT-OSS adapter keys")
    return shapes


def config():
    return encode(dict(base_model_name_or_path=BASE, bias="none", inference_mode=True,
                       lora_alpha=32, lora_dropout=0.0, peft_type="LORA", r=32,
                       target_modules=MODULES, target_parameters=PARAMETERS, task_type="CAUSAL_LM"))


def paths(run, step):
    if step not in range(8, 65, 8):
        raise ValueError("Expected a B96 checkpoint at step 8, 16, ..., 64")
    cp = run.resolve() / f"train/checkpoints/global_step_{step}"
    actor = cp / "actor"
    dest = run.resolve() / f"s{step}/adapter"
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if not (cp / "data.pt").is_file():
        raise ValueError("Missing sampler state")
    meta = json.loads((actor / "lora_train_meta.json").read_text())
    if (meta["r"], meta["lora_alpha"], meta["task_type"]) != (32, 32, "CAUSAL_LM"):
        raise ValueError("Expected GPT-OSS rank-32 LoRA metadata")
    return actor, dest


def export(run, step):
    actor, dest = paths(run, step)
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from local_ct.export import digest, keys_of, merge, shard_files

    shards = shard_files(actor)
    if len(shards) != 4:
        raise ValueError("Expected a four-rank FSDP checkpoint")
    shapes = schema()
    states = [keys_of(torch.load(p, weights_only=True, map_location="cpu", mmap=True), shapes)
              for p in shards]
    tensors = {key: merge(key, [s.pop(key) for s in states], shape)
               for key, shape in shapes.items()}
    if any(t.dtype != torch.float32 for t in tensors.values()):
        raise ValueError("Expected F32 actor parameters")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as staging:
        tmp = Path(staging)
        cfg = tmp / "adapter_config.json"
        cfg.write_bytes(config())
        saved = tmp / "adapter_model.safetensors"
        save_file(tensors, str(saved), metadata={"format": "pt"})
        with safe_open(saved, framework="pt", device="cpu") as f:
            if set(f.keys()) != set(shapes) or any(
                not torch.equal(f.get_tensor(k), t) for k, t in tensors.items()
            ):
                raise ValueError("Export verification failed")
        report = dict(actor=str(actor), world_size=4, reference="GPT-OSS-20B rank-32 schema",
                      reference_config_sha256=digest(cfg), adapter_sha256=digest(saved),
                      tensors=len(tensors), parameters=sum(t.numel() for t in tensors.values()))
        (tmp / "export.json").write_bytes(encode(report))
        tmp.rename(dest)
    return report


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    print(json.dumps(export(**vars(parser.parse_args())), indent=2))
