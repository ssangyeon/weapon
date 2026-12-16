"""Pin the same Harmony prompt IDs and sampling design for both checkpoints."""
import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from local_ct.figure2.tasks import build_tasks
from src.training.tinker_common import apply_renderer_date, load_renderer
from src.evals.base import force_thinking_prompt
from src.evals.ifbench.eval import require_nltk_resources
from transformers import AutoTokenizer

RENDERER = "gpt_oss_medium_reasoning"


def write_once(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False), file=stream)
    if path.exists() and tmp.read_bytes() != path.read_bytes():
        raise RuntimeError(f"Existing input differs, choose a new run directory: {path}")
    tmp.replace(path)


def prepare(root):
    root.mkdir(exist_ok=True, parents=True)
    require_nltk_resources()
    tasks = build_tasks()
    assert len(tasks) == 4445
    tok = AutoTokenizer.from_pretrained(os.environ["CT_MODEL"], local_files_only=True)
    renderer = load_renderer("openai/gpt-oss-20b", RENDERER, tok)
    apply_renderer_date(renderer, "2026-08-20")
    stops = list(renderer.get_stop_sequences())
    assert stops and all(isinstance(t, int) for t in stops)
    prompts = []
    cache = {}
    for i, task in enumerate(tasks):
        k = json.dumps(task["messages"], ensure_ascii=False, sort_keys=True)
        if k not in cache:
            cache[k] = list(force_thinking_prompt(renderer, tok, task["messages"], RENDERER).to_ints())
        ids = cache[k]
        limit = 20480 if task["panel"] in ("a","b") else 16384
        if not ids or len(ids) + limit > 32768:
            raise ValueError("Invalid prompt length")
        # Common random numbers across both checkpoints, independent by sample.
        seed = int(hashlib.sha256(("0:" + task["id"]).encode()).hexdigest()[:8], 16)
        prompts.append(dict(id=task["id"], panel=task["panel"], ids=ids, seed=seed, stops=stops,
                            temperature=task["temperature"], max_tokens=limit, rank=i % 2))
    assert len({t["seed"] for t in prompts}) == len(tasks)
    write_once(root/"tasks.jsonl", tasks)
    write_once(root/"prompts.jsonl", prompts)
    manifest = {f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in ["tasks.jsonl","prompts.jsonl"]}
    manifest["tokenizer"] = hashlib.sha256((Path(os.environ["CT_MODEL"])/"tokenizer.json").read_bytes()).hexdigest()
    write_once(root/"inputs.json", [manifest])
    print("Prepared",dict(Counter(t["panel"] for t in tasks)),"max input",max(len(t["ids"]) for t in prompts),
          "stop IDs",stops,"unique conversations",len(cache),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    prepare(p.parse_args().root)
