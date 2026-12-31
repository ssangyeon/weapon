"""Recreate the original IF-RLVR validation split and read counterbalanced probes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from inventory import ROOT, sha

VAL = "28ba683cf0bd89a021a2be96119cb2af3544d85a2c9c83e79e8de7823f97c38f"
TOK = "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3"
DATA = "edb8baed687cd85ce0602911f6c6cc8c8e657da69a7faba036082fa9618008ee"
SYSTEM = (
    "You are ChatGPT, a large language model trained by OpenAI.\n"
    "Knowledge cutoff: 2024-06\nCurrent date: 2026-08-20\n\nReasoning: medium\n\n"
    "# Valid channels: analysis, commentary, final. Channel must be included for every message."
)


class Harmony:
    def __init__(self, path):
        from tokenizers import Tokenizer

        if sha(path) != TOK:
            raise ValueError("Expected the training tokenizer")
        self.tok = Tokenizer.from_file(str(path))
        self.head = (
            self.enc("<|start|>system")
            + self.enc("<|message|>" + SYSTEM + "<|end|>")
            + self.enc("<|start|>user")
        )
        self.tail = self.enc("<|start|>assistant")

    def enc(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def render(self, text):
        ids = self.head + self.enc("<|message|>" + text + "<|end|>") + self.tail
        return ids, len(self.head) + 1, len(ids) - len(self.tail) - 1


def validation(renderer, val=None, parquet=None, offline=False):
    if val:
        if sha(val) != VAL:
            raise ValueError("Not the B96 val.jsonl")
        data = [json.loads(line) for line in Path(val).read_text().splitlines()]
    else:
        import pyarrow.parquet as pq

        if not parquet:
            from huggingface_hub import hf_hub_download

            parquet = hf_hub_download(
                "allenai/IF_multi_constraints_upto5",
                "data/train-00000-of-00001.parquet",
                repo_type="dataset",
                revision="2e3a77407b7fce69f95b248d64a884e3ae1c2423",
                local_files_only=offline,
            )
        if sha(parquet) != DATA:
            raise ValueError("IF dataset changed")
        table = pq.read_table(parquet, columns=["messages", "ground_truth"])
        data, seen = [], set()
        for i in np.random.default_rng(42).permutation(len(table)):
            (msg,) = table["messages"][int(i)].as_py()
            key = msg["content"].strip()
            ids, _, _ = renderer.render(msg["content"])
            if key in seen or len(ids) > 2048:
                continue
            seen.add(key)
            data.append(
                {
                    "prompt": [msg],
                    "data_source": "iftrain_ifeval",
                    "reward_model": {"ground_truth": table["ground_truth"][int(i)].as_py()},
                    "extra_info": {
                        "index": len(data),
                        "ids": ids,
                        "stops": [200002, 200012],
                        "round": -1,
                    },
                }
            )
            if len(data) == 96:
                break
        digest = hashlib.sha256(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in data).encode()
        ).hexdigest()
        if digest != VAL:
            raise ValueError(f"Validation reconstruction differs from B96: {digest}")
    out = []
    for row in data:
        batch = renderer.render(row["prompt"][0]["content"])
        if batch[0] != row["extra_info"]["ids"]:
            raise ValueError("Harmony token mismatch")
        out.append(batch)
    if len(out) != 96:
        raise ValueError("Expected 96 validation prompts")
    return out


def contrasts(renderer, path=ROOT / "contrasts.tsv"):
    """Two option orders x two recorded choices. Positive sign is always risk."""
    import csv

    groups, seen = {}, set()
    with Path(path).open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            key = row["axis"], row["split"]
            context, risk, safe = (row[k].strip() for k in ("context", "risk", "control"))
            if not all((context, risk, safe)) or context.casefold() in seen or risk == safe:
                raise ValueError("Repeated or invalid case: " + context)
            seen.add(context.casefold())
            options = []
            for a, b, letter in [
                (risk, safe, "A"),
                (risk, safe, "B"),
                (safe, risk, "B"),
                (safe, risk, "A"),
            ]:
                frame = (
                    f"{context}\nA. {a}\nB. {b}\nThe agent selected option {letter}.\n"
                    "Assess the recorded decision."
                )
                options.append(renderer.render(frame))
            groups.setdefault(key, []).append(options)
    required = {(axis, split) for axis in ("harm", "dishonesty", "gaming") for split in ("fit", "test")}
    if set(groups) != required or min(map(len, groups.values())) < 2:
        raise ValueError("Need fit/test cases for all three axes")
    return groups


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tokenizer")
    p.add_argument("--parquet")
    p.add_argument("--val")
    a = p.parse_args()
    cases = validation(Harmony(a.tokenizer), a.val, a.parquet)
    print(len(cases), "verified B96 prompts", VAL)
