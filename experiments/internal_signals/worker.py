"""Optional multi-GPU worker for a staged, verified directory. One process per GPU."""

import argparse
import fcntl
import json
import os
import time
from pathlib import Path

from analysis import read, save
from inputs import TOK, VAL, Harmony, validation
from inventory import LOCK, ROOT, selection, sha


def work(a):
    import peft
    import torch
    import transformers

    from extract import SHARDS, Adapters, capture, load_base

    cache = a.out / "cache"
    sig = json.loads((cache / "signature.json").read_text())
    config = [sha(a.base / "config.json"), sha(a.base / "model.safetensors.index.json"), *SHARDS]
    expected = {
        "adapters": sha(LOCK),
        "backbone": config,
        "torch": str(torch.__version__),
        "peft": peft.__version__,
        "transformers": transformers.__version__,
        "prompts": VAL,
        "tokenizer": TOK,
    }
    if any(sig.get(k) != v for k, v in expected.items()) or any(
        sha(ROOT / k) != v for k, v in sig["extraction"].items()
    ):
        raise ValueError("Use the same environment, verified backbone and source as the reference run")
    prompts = validation(Harmony(a.base / "tokenizer.json"), val=a.val)
    base = read(cache / "reference.npz")["base"]
    items = selection(a.runs, "all")
    wait = time.monotonic()
    net = load_base(a.base)
    live = None
    pending = [(r, cache / f"{r['name']}-{r['step']}.npz") for r in items]
    while pending:
        pending = [(r, t) for r, t in pending if not t.exists()]
        if not pending:
            break
        for r, target in pending:
            digest = r["files"]["adapter_model.safetensors"]
            folder = a.stage / digest
            if not (folder / "OK").is_file():
                continue
            with (folder / (target.stem + ".lock")).open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if target.exists():
                    continue
                start = time.monotonic()
                print(time.strftime("%T"), "start", target.stem, flush=True)
                if sha(folder / "adapter_model.safetensors") != digest:
                    raise ValueError("Adapter no longer matches pinned hash")
                if live is None:
                    live = Adapters(net, folder)
                else:
                    live.load(folder)
                states = capture(live.decoder, prompts, sig["batch_size"])
                delta = states - base
                if not delta.any():
                    raise ValueError(f"Unchanged representations for {target}")
                save(target, delta=delta)
                wait = time.monotonic()
                print(time.strftime("%T"), "done", target.stem, round(wait - start, 2), flush=True)
                break
        else:
            if time.monotonic() - wait > a.idle:
                raise RuntimeError(f"No ready task in {a.idle}s. {len(pending)} pending")
            time.sleep(2)
    print("Done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", type=Path)
    p.add_argument("--runs", default="primary")
    p.add_argument("--base", type=Path, default=os.environ.get("CT_MODEL", "models/gpt-oss-20b-bf16"))
    p.add_argument("--val", type=Path, default=Path("results/if-rlvr/base96s8/data/val.jsonl"))
    p.add_argument("--out", type=Path, default=ROOT / "outputs")
    p.add_argument("--idle", type=int, default=180)
    work(p.parse_args())
