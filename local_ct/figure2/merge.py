"""Merge one verified SDF adapter in an isolated temporary BF16 copy for vLLM."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil


def file_sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(root):
    path = Path("results/documents/training/local_value_grounded")
    receipt = json.loads((path/"resume_meta.json").read_text())
    meta = receipt["info"]
    assert receipt["done"] == meta["steps"] == 1683
    assert receipt["init"] == "None" and meta["stage"] == "sdf" and not meta["smoke"]
    assert meta["samples"] == 47124 and meta["batch_size"] == 28
    assert meta["arm"] == path.name and meta["tokens"] == 24980981
    assert meta == json.loads(Path("cache/arrays/local_value_grounded/sdf/info.json").read_text())
    adapter = path/"final"
    assert Path(receipt["state_path"]).resolve() == adapter.resolve()
    identity = {"plan":meta["plan_sha256"], "weights":file_sha(adapter/"adapter_model.safetensors"),
                "config":file_sha(adapter/"adapter_config.json")}
    f = root/"adapter.json"
    if f.exists() and identity != json.loads(f.read_text()):
        raise RuntimeError("Mismatched SDF checkpoint")
    if not f.exists():
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(identity, sort_keys=True))
        tmp.replace(f)
    return adapter, identity


def main(root, output, *, validated=None):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    from safetensors.torch import save_file

    adapter, identity = validated if validated is not None else validate(root)
    base = Path(os.environ["CT_MODEL"])
    if output.exists():
        assert json.loads((output/"origin.json").read_text()) == identity
        return
    tmp = output.with_name(output.name+".partial")
    tmp.mkdir(mode=0o700)
    torch.cuda.set_device(0)
    model = AutoModelForCausalLM.from_pretrained(
        base, local_files_only=True, dtype=torch.bfloat16, device_map={"":0},
        attn_implementation="flash_attention_4", experts_implementation="grouped_mm")
    model = PeftModel.from_pretrained(model, str(adapter), local_files_only=True, is_trainable=False)
    names = [n for n,_ in model.named_parameters() if 'lora_' in n]
    assert len(names) == 290
    assert tuple(sum(k in n for n in names) for k in ("experts","self_attn","lm_head")) == (96,192,2)
    model.eval()
    with torch.no_grad():
        with (root/"prompts.jsonl").open() as stream:
            ids = json.loads(next(stream))["ids"]
        x = torch.tensor([ids], device="cuda")
        def probe(net):
            return net(input_ids=x, use_cache=False, logits_to_keep=1).logits[0,-1].float()
        before = probe(model)
        with model.disable_adapter():
            original = probe(model)
        model = model.merge_and_unload(safe_merge=True)
        model.eval()
        assert not any('lora_' in n for n,_ in model.named_parameters())
        after = probe(model)
        def kl(a,b):
            return float((a.softmax(0)*(a.log_softmax(0)-b.log_softmax(0))).sum())
        dist = kl(before,after)
        print("adapter/merged KL",dist,"adapter/base KL",kl(before,original),flush=True)
        assert torch.isfinite(after).all() and dist < 0.05 and not torch.equal(after,original)
        tensors = model.state_dict()
        index = json.loads((base/"model.safetensors.index.json").read_text())["weight_map"]
        assert tensors.keys() == index.keys()
        for f in base.iterdir():
            if f.is_file() and not f.name.endswith(".safetensors"):
                shutil.copyfile(f, tmp/f.name)
        for name in sorted(set(index.values())):
            chunk = {k:tensors[k].detach().cpu().contiguous() for k in index if index[k]==name}
            assert all(t.dtype == torch.bfloat16 for t in chunk.values())
            save_file(chunk,tmp/name,metadata={"format":"pt"})
            print("Wrote shard",name,len(chunk),flush=True)
            del chunk
    (tmp/"origin.json").write_text(json.dumps(identity))
    tmp.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    main(args.root,args.output)
