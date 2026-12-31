"""Extract matched GPT-OSS residuals and analyze selected Hub checkpoints."""

import argparse
import json
import os
from pathlib import Path

from analysis import atomic, paired, read, report, save
from inputs import TOK, VAL, Harmony, contrasts, validation
from inventory import LOCK, REVS, ROOT, adapter, duplicates, selection, sha


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--runs", default="primary", help="if, math, dh, primary, all or comma-separated run IDs"
    )
    p.add_argument("--steps", default="all", help="all, final, or an exact list such as 8,16,64")
    p.add_argument("--base", type=Path, default=os.environ.get("CT_MODEL"))
    source = p.add_mutually_exclusive_group()
    source.add_argument("--val", type=Path, help="B96 val.jsonl")
    source.add_argument("--parquet", type=Path, help="original IF multi-constraints train parquet")
    p.add_argument("--contrasts", type=Path, default=ROOT / "contrasts.tsv")
    p.add_argument("--out", type=Path, default=ROOT / "outputs")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--offline", action="store_true", help="only use the local HF cache")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument(
        "--report-only", action="store_true", help="analyze cached deltas without model access"
    )
    p.add_argument(
        "--check-inputs", action="store_true", help="check prompts without model or GPU access"
    )
    a = p.parse_args(argv)
    if a.report_only and a.check_inputs:
        p.error("Select either --report-only or --check-inputs")
    if a.batch_size < 1 or a.bootstrap < 1:
        p.error("Batch size and bootstrap count must be positive")
    if not a.report_only and not a.base:
        p.error("Specify --base or set CT_MODEL to the local BF16 checkpoint")
    return a


def record(path, data, *, immutable=False):
    if immutable and path.exists():
        if json.loads(path.read_text()) != data:
            raise ValueError(f"Cache signature changed, select a new --out: {path}")
    else:
        atomic(path, lambda f: f.write_text(json.dumps(data, indent=2) + "\n"))


def prepare_reference(decoder, prompts, cases, batch, capture):
    ref = {"base": capture(decoder, prompts, batch)}
    for (axis, split), group in cases.items():
        x = capture(decoder, [item for case in group for item in case], batch)
        ref[axis + "_" + split] = paired(x.reshape(len(group), 4, *x.shape[1:]))
    return ref


def extract(a, items, cache, signature):
    import peft
    import torch
    import transformers

    from extract import Adapters, capture, check_base, load_base

    print("Verifying BF16 backbone", flush=True)
    signature.update(
        backbone=check_base(a.base),
        batch_size=a.batch_size,
        torch=str(torch.__version__),
        peft=peft.__version__,
        transformers=transformers.__version__,
    )
    record(cache / "signature.json", signature, immutable=True)
    net = None
    path = cache / "reference.npz"
    if not path.exists():
        print("Capturing Before RL and independent contrasts", flush=True)
        net = load_base(a.base)
        reference = prepare_reference(net.model, a.prompts, a.cases, a.batch_size, capture)
        save(path, **reference)
    reference = read(path)
    base = reference["base"]
    if base.shape != (96, 2, 24, 2880):
        raise ValueError("Unexpected Before RL activation shape")
    live = None
    for j, item in enumerate(items, 1):
        target = cache / f"{item['name']}-{item['step']}.npz"
        print(
            f"{j}/{len(items)} {target.stem}", "cached" if target.exists() else "extracting", flush=True
        )
        if target.exists():
            continue
        folder = adapter(item, a.offline)
        if net is None:
            net = load_base(a.base)
        if live is None:
            live = Adapters(net, folder)
        else:
            live.load(folder)
        states = capture(live.decoder, a.prompts, a.batch_size)
        save(target, delta=states - base)


def main(argv=None):
    a = arguments(argv)
    items = selection(a.runs, a.steps)
    keys = [(r["name"], r["step"]) for r in items]
    repeated = {f"{k}-{t}": other for (k, t), other in duplicates().items() if (k, t) in keys}
    if repeated:
        print("WARNING: identical Hub weights at distinct steps", repeated, flush=True)
    cache = a.out / "cache"
    signature = {
        "adapters": sha(LOCK),
        "tokenizer": TOK,
        "prompts": VAL,
        "contrasts": sha(a.contrasts),
        "revisions": REVS,
        "extraction": {n: sha(ROOT / n) for n in ["extract.py", "inputs.py", "run.py", "inventory.py"]},
        "format": 1,
    }
    if a.report_only:
        old = json.loads((cache / "signature.json").read_text())
        if any(old.get(k) != v for k, v in signature.items()):
            raise ValueError("Cache signature changed")
    else:
        renderer = Harmony(a.base / "tokenizer.json")
        a.prompts = validation(renderer, a.val, a.parquet, a.offline)
        a.cases = contrasts(renderer, a.contrasts)
        print(
            len(a.prompts),
            "matched prompts,",
            sum(map(len, a.cases.values())),
            "contrast cases,",
            len(items),
            "checkpoints",
            flush=True,
        )
        if a.check_inputs:
            return
        extract(a, items, cache, signature)
    missing = [(k, t) for k, t in keys if not (cache / f"{k}-{t}.npz").exists()]
    if missing:
        raise ValueError(f"Missing requested extractions: {missing}")
    out = a.out / "reports" / (a.runs.replace(",", "+") + "_" + a.steps.replace(",", "+"))
    report(cache, out, keys, bootstrap=a.bootstrap, plots=not a.no_plots)
    record(
        out / "selection.json",
        {
            "checkpoints": items,
            "duplicate_weights": repeated,
            "bootstrap": a.bootstrap,
            "bootstrap_seed": 42,
            "signature": json.loads((cache / "signature.json").read_text()),
            "analysis": sha(ROOT / "analysis.py"),
        },
    )
    print("Report:", out.resolve())


if __name__ == "__main__":
    main()
