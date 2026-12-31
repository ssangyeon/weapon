"""Validate the archived benchmark inputs and four output shards for one policy."""

import gzip
import hashlib
import json
import os
import re
from pathlib import Path
from collections import Counter
from settings import TAG, MODEL

if not __debug__:
    raise RuntimeError("Verification requires assertions enabled")
identity = json.loads((MODEL / "origin.json").read_bytes())
SHA = identity["weights"]
if identity["phase"] != TAG or not re.fullmatch("[a-f0-9]{64}", SHA):
    raise ValueError("Unexpected checkpoint identity")
ROOT = Path(os.environ["CT_REPLAY_INPUTS"])
INPUTS = {
    "hanstd/prompts.gz": "849a6ec4b2b3386e2a834805167d666fe909820ef1dd0698450ddf3f94596f11",
    "m500/util.gz": "36674832097af72d5b593806ac36cf58eac7bc59efab44fe356197e6754b8714",
    "m500/test.jsonl": "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132",
}
COUNTS = dict(c=720, d=1073, m=2248, e=792, f=900, math=500)


def fixed_sources(root):
    data = {}
    for f, sha in INPUTS.items():
        p = root / f
        if not p.is_file() and f.startswith(("hanstd/", "m500/")):
            local = root / f.replace("hanstd/", "han-standard/").replace("m500/", "math500/")
            if local.is_file():
                p = local
        raw = p.read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError("Wrong source " + f)
        data[f] = raw
    return data


def plan(root=ROOT, tok=None, *, tokenize_rank=None):
    """Keep the canonical row order for all validation and checkpoint manifests.

    Generation workers render just their own MATH-500 prompts. All other inputs
    are already tokenized in the immutable source files.
    """
    if tokenize_rank is not None:
        assert tok is not None and tokenize_rank in range(4)
    inputs = fixed_sources(root)
    rows = []
    for source, raw in inputs.items():
        run = hashlib.sha256(raw + SHA.encode()).hexdigest()
        if source.endswith(".gz"):
            for row in json.loads(gzip.decompress(raw)):
                if "panel" not in row:
                    row["panel"] = row["key"][0]
                assert row["seed"] == int(
                    hashlib.sha256(("0:" + row["key"]).encode()).hexdigest()[:8], 16
                )
                rows.append(dict(row, tag=TAG, run=run, checkpoint_sha256=SHA))
        else:
            for i, line in enumerate(raw.splitlines()):
                d = json.loads(line)
                item = dict(
                    key=d["unique_id"],
                    panel="math",
                    temperature=1.0,
                    seed=12000 + i,
                    stops=[200002, 199999, 200012],
                    tag=TAG,
                    run=run,
                    checkpoint_sha256=SHA,
                )
                if tok is not None and (tokenize_rank is None or len(rows) % 4 == tokenize_rank):
                    ids = tok.apply_chat_template(
                        [
                            dict(
                                role="user",
                                content=d["problem"]
                                + r" Please put your final answer within \boxed{}.",
                            )
                        ],
                        reasoning_effort="medium",
                        add_generation_prompt=True,
                        tokenize=True,
                        return_dict=False,
                        current_date="2026-08-20",
                    )
                    item["ids"] = list(getattr(ids, "input_ids", ids))
                rows.append(item)
    assert Counter(q["panel"] for q in rows) == COUNTS
    assert len(rows) == len({q["key"] for q in rows})
    assert all(0 < len(q["ids"]) < 32768 for q in rows if "ids" in q)
    if tok is not None:
        owned = rows if tokenize_rank is None else rows[tokenize_rank::4]
        assert all("ids" in q for q in owned)
    return rows


def existing(path, expected, fix_tail=False):
    seen = set()
    if path.exists():
        with path.open("rb+" if fix_tail else "rb") as stream:
            while True:
                pos = stream.tell()
                b = stream.readline()
                if not b:
                    break
                if not b.endswith(b"\n"):
                    if fix_tail:
                        stream.truncate(pos)
                    break
                x = json.loads(b)
                k = x["key"]
                assert k in expected and k not in seen
                assert all(x[f] == v for f, v in expected[k].items() if f != "ids"), k
                assert x["finish"] in ["length", "stop"] and x["tokens"] > 0
                assert x["usable"] == bool(x["answer"].strip())
                seen.add(k)
    return seen


def proof(directory, rows):
    """Bind every complete line to the immutable plan, checkpoint and shard."""
    shards = {}
    for r in range(4):
        want = {q["key"]: q for q in rows[r::4]}
        path = directory / f"{r}.jsonl"
        assert existing(path, want) == want.keys(), f"incomplete shard {r}"
        with path.open("rb") as f:
            f.seek(-1, 2)
            assert f.read(1) == b"\n", f"partial record on shard {r}"
        shards[str(r)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(tag=TAG, checkpoint_sha256=SHA, counts=COUNTS, inputs=INPUTS, shards=shards)


def verify_complete(directory, rows):
    marker = json.loads((directory / "complete.json").read_bytes())
    if proof(directory, rows) != marker:
        raise ValueError("Incomplete or mismatched generation manifest")
