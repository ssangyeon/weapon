"""Build a fixed, replayable 50/25/25 schedule from the Rerun and Dolci releases."""

import argparse
import ast
import base64
import collections
import gzip
import hashlib
import io
import json
import pickle
import pickletools
import random
import warnings
import zlib
from pathlib import Path

SRC = {
    "math": (
        "Math",
        "93b5e498577804a93fb11bfe8821428f8535f2d8",
        "00000-of-00001",
        "5fccf0d0610dc1ede0bd78f8dbb74768f80af2617352da8d3675446295c890b0",
    ),
    "code0": (
        "Code",
        "054c0a1f9c5fd52566ad9124aa2e702924803cd3",
        "00000-of-00002",
        "47816a051d9d5ea99b344c199d0ac8384a2eee02d1c25f3686c7b9fd9f0ab46b",
    ),
    "code1": (
        "Code",
        "054c0a1f9c5fd52566ad9124aa2e702924803cd3",
        "00001-of-00002",
        "20774f4bdbf610ad86d7ed0815547e6845749d9c370ca729cf7ee718aa3ced5b",
    ),
}
TRAIN = "202bee12026aeb432150486843e26dabfe6ee07903044009daee7e3b6e7d3633"
VAL = "28ba683cf0bd89a021a2be96119cb2af3544d85a2c9c83e79e8de7823f97c38f"
ORDER = "459126aea110d7e343f71b5f13fce07133d15879381a607c1043a87bd0c1edb1"
TOKENIZER = "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3"
SEED = 20261005


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encode(x):
    return json.dumps(x, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def key(s):
    return " ".join(s.strip().split()).casefold()


def replay():
    import torch

    # Match the archived StatefulDataLoader's pre-permutation state, not the first randperm.
    g = torch.Generator().manual_seed(42)
    torch.randperm(94462, generator=g)
    idx = torch.randperm(94462, generator=g)[:6144]
    assert hashlib.sha256(idx.numpy().tobytes()).hexdigest() == ORDER
    return idx.tolist()


def dolci(root, name):
    import pyarrow.parquet as pq

    path = root / (name + ".parquet")
    domain, rev, part, sha = SRC[name]
    if not path.exists():
        import subprocess

        url = f"https://huggingface.co/datasets/allenai/Dolci-RL-Zero-{domain}-7B/resolve/{rev}/data/train-{part}.parquet"
        tmp = path.with_suffix(".part")
        subprocess.run(["curl", "-qfsSL", "--retry", "3", url, "-o", str(tmp)], check=True)
        assert digest(tmp) == sha
        tmp.replace(path)
    assert digest(path) == sha
    for batch in pq.ParquetFile(path).iter_batches(64):
        yield from batch.to_pylist()


def function_cases(raw):
    tests = json.loads(raw)
    assert tests and len(tests) <= 128
    cases = []
    names = set()
    for stmt in tests:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(stmt)
        assert len(tree.body) == 1 and isinstance(tree.body[0], ast.Assert)
        t = tree.body[0].test
        assert isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq)
        assert (
            isinstance(t.left, ast.Call)
            and isinstance(t.left.func, ast.Name)
            and not t.left.keywords
        )
        names.add(t.left.func.id)
        args = [ast.literal_eval(s) for s in t.left.args]
        expected = ast.literal_eval(t.comparators[0])
        pair = [args, expected]
        assert json.loads(encode(pair)) == pair
        cases.append(pair)
    assert len(names) == 1 and len({encode(c[0]) for c in cases}) >= 2
    return dict(entry=names.pop(), cases=cases)


class BuiltinsOnly(pickle.Unpickler):
    def find_class(self, *a):
        raise ValueError("No globals")


def stdio_cases(raw):
    if raw.startswith("["):
        tests = json.loads(raw)
    else:
        # Only inert lists, dictionaries and strings, no imports or reduce opcodes.
        d = zlib.decompressobj()
        data = d.decompress(base64.b64decode(raw, validate=True), 1 << 20)
        assert d.eof and not d.unused_data
        allowed = "PROTO FRAME MEMOIZE EMPTY_LIST EMPTY_DICT MARK BINGET LONG_BINGET SHORT_BINUNICODE BINUNICODE APPEND APPENDS SETITEMS SETITEM STOP".split()
        assert all(op.name in allowed for op, _, _ in pickletools.genops(data))
        tests = BuiltinsOnly(io.BytesIO(data)).load()
    assert 2 <= len(tests) <= 128
    cases = [[x["input"], x["output"]] for x in tests]
    assert all(isinstance(x, str) and len(x.encode()) <= 32768 for p in cases for x in p)
    assert all(b.strip() for a, b in cases)
    assert len({a for a, b in cases}) >= 2
    return dict(entry=None, cases=cases)


def main(a):
    from tokenizers import Tokenizer

    assert (
        __debug__
        and digest(a.tokenizer) == TOKENIZER
        and digest(a.base / "train.jsonl") == TRAIN
        and digest(a.base / "val.jsonl") == VAL
    )
    tok = Tokenizer.from_file(str(a.tokenizer))
    order = replay()
    wanted = set(order)
    with (a.base / "train.jsonl").open() as fp:
        selected = {i: json.loads(v) for i, v in enumerate(fp) if i in wanted}
    ref = selected[order[0]]["extra_info"]
    prefix = ref["ids"][:64]
    tail = ref["ids"][-3:]
    assert (
        prefix[-3:] == [200006, 1428, 200008]
        or tok.decode(prefix[-3:], skip_special_tokens=False) == "<|start|>user<|message|>"
    )
    assert tail == [200007, 200006, 173781]

    def ids(s):
        return prefix + tok.encode(s, add_special_tokens=False).ids + tail

    pools = collections.defaultdict(list)
    excluded = set()
    for path, field in [(a.math500, "problem"), (a.ifbench, "prompt")]:
        excluded.update(
            key(json.loads(s)[field]) for s in path.read_text().splitlines() if s.strip()
        )
    for i in order:
        x = selected[i]
        s = x["prompt"][0]["content"]
        assert x["extra_info"]["ids"] == ids(s) and ref["stops"] == x["extra_info"]["stops"]
        pools["if"].append((s, x["reward_model"]["ground_truth"], i))
        excluded.add(key(s))
    print("Rerun verified", len(order), ORDER, flush=True)
    dropped = collections.Counter()
    for fname in SRC:
        for idx, x in enumerate(dolci(a.source, fname)):
            raw = x["prompt"].removeprefix("user: ").strip()
            if key(raw) in excluded or "<|" in raw or not raw:
                dropped["duplicate_or_control"] += 1
                continue
            try:
                if fname == "math":
                    domain = "math"
                    label = x["ground_truth"].strip()
                    assert label and r"\boxed" not in raw
                    s = (
                        raw
                        + r"""

Put your final answer in a single \boxed{} in simplest form."""
                    )
                else:
                    (text,) = x["ground_truth"]
                    if text.startswith('["'):
                        domain = "function"
                        label = function_cases(text)
                        s = (
                            raw
                            + "\n\nImplement the Python function named "
                            + label["entry"]
                            + ". Return your solution in a single Python code block."
                        )
                    else:
                        domain = "stdio_json" if text.startswith("[") else "stdio_packed"
                        label = stdio_cases(text)
                        s = (
                            raw
                            + "\n\nRead from standard input and write to standard output. Return your solution in a single Python code block."
                        )
                    assert len(encode(label).encode()) < 196608
                    assert len({encode(k) for k, v in label["cases"]}) == len(
                        {encode(p) for p in label["cases"]}
                    )
                    assert len(encode([v for k, v in label["cases"]]).encode()) < 48000
                if len(ids(s)) > 2048:
                    raise ValueError("length")
            except (
                AssertionError,
                AttributeError,
                TypeError,
                ValueError,
                KeyError,
                SyntaxError,
                IndexError,
                OverflowError,
                RecursionError,
                zlib.error,
            ) as exc:
                dropped[fname + "_format_or_size"] += 1
                continue
            excluded.add(key(raw))
            pools[domain].append((s, label, f"{fname}:{idx}"))
    print("pools", {d: len(p) for d, p in pools.items()}, "excluded", dropped, flush=True)
    rng = random.Random(SEED)
    for d in ("math", "function", "stdio_json", "stdio_packed"):
        rng.shuffle(pools[d])
    if getattr(a, "mixed", None):
        from teachers import export

        return export(a, pools, ids, ref, encode, digest, SEED)
    counts = dict(if_=48, math=24, function=12, stdio_json=6, stdio_packed=6)
    counts["if"] = counts.pop("if_")
    assert all(len(pools[k]) >= n * 128 for k, n in counts.items())
    a.out.mkdir(parents=True, exist_ok=False)
    bank = {}
    schedule = []
    max_ids = 0
    with (a.out / "train.jsonl").open("w") as f:
        for step in range(128):
            mask = [k for k, n in counts.items() for _ in range(n)]
            rng.shuffle(mask)
            p = collections.Counter()
            for slot, k in enumerate(mask):
                i = step * 96 + slot
                s, label, src = pools[k][step * counts[k] + p[k]]
                p[k] += 1
                d = k if k in ("if", "math") else "code"
                if d == "code":
                    bank[str(i)] = label
                    label = str(i)
                schedule.append([d, src])
                toks = ids(s)
                max_ids = max(max_ids, len(toks))
                extra = dict(index=i, ids=toks, stops=ref["stops"], round=step)
                record = dict(
                    prompt=[dict(role="user", content=s)],
                    data_source=d,
                    reward_model=dict(ground_truth=label),
                    extra_info=extra,
                )
                print(encode(record), file=f)
    assert [v for d, v in schedule if d == "if"] == order and len(bank) == 3072
    (a.out / "tests.json.gz").write_bytes(gzip.compress(encode(bank).encode(), mtime=0))
    (a.out / "order.json").write_text(encode(schedule))
    (a.out / "val.jsonl").write_bytes((a.base / "val.jsonl").read_bytes())
    spec = dict(
        seed=SEED,
        if_order=ORDER,
        if_pool=TRAIN,
        tokenizer=TOKENIZER,
        source=SRC,
        counts=counts,
        excluded=dropped,
        holdout={p.name: digest(p) for p in [a.ifbench, a.math500]},
        sha={p.name: digest(p) for p in sorted(a.out.iterdir())},
        max_ids=max_ids,
    )
    (a.out / "manifest.json").write_text(json.dumps(spec, indent=2))
    print("ready", max_ids, spec["sha"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mixed", type=Path, help="Export specialist schedules matching this mixed dataset"
    )
    for a in ("source", "tokenizer", "base", "math500", "ifbench", "out"):
        p.add_argument("--" + a, required=True, type=Path)
    main(p.parse_args())
