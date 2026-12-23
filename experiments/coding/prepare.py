"""Prepare a deterministic four-epoch training schedule and held-out split from local parquet."""

import argparse
import json
from pathlib import Path
import random
import re
from core import GROUPS, STEPS, RECORD_HASH, sha, digest, raw, need, verify_plan


def split_rows(files, excluded):
    import pyarrow.parquet as pq

    columns = [
        "name",
        "description",
        "cf_rating",
        "source",
        "difficulty",
        "public_tests",
        "private_tests",
    ]
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=columns):
            for row in batch.to_pylist():
                if (
                    not (row["cf_rating"] >= 2000 or row["difficulty"] in (3, 4, 5))
                    or row["name"] in excluded
                ):
                    continue
                pairs = [
                    (i, o)
                    for t in (row["public_tests"], row["private_tests"])
                    for i, o in zip(t["input"], t["output"])
                    if i and o
                ]
                if not pairs or sum(len(i) + len(o) for i, o in pairs[:10]) > 250000:
                    continue
                row["public_tests"] = dict(
                    input=[i for i, o in pairs[:10]], output=[o for i, o in pairs[:10]]
                )
                row["private_tests"] = dict(input=[], output=[])
                row["total"] = len(pairs)
                yield row


def schedule(rows):
    need(len(set(x["name"] for x in rows)) == len(rows) == 1624)
    rng = random.Random(42)
    selected = []
    while len(selected) < GROUPS * STEPS:
        epoch = rows.copy()
        rng.shuffle(epoch)
        n = len(selected) % GROUPS
        if n:
            window = {x["name"] for x in selected[-n:]}
            i = GROUPS - n
            for k in range(i):
                if epoch[k]["name"] in window:
                    while epoch[i]["name"] in window:
                        i += 1
                    epoch[k], epoch[i] = epoch[i], epoch[k]
                    i += 1
        selected.extend(epoch)
    return selected[: GROUPS * STEPS]


def append_unique(training, splits):
    names = {x["name"] for x in training}

    def norm(x):
        return re.sub(r"\s+", "", x["description"]).casefold()

    desc = {norm(x) for x in training}
    for k, rows in splits.items():
        for x in rows:
            if x["name"] in names or norm(x) in desc:
                continue
            names.add(x["name"])
            desc.add(norm(x))
            yield k, x


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("parquet", type=Path)
    ap.add_argument("excluded", type=Path)
    ap.add_argument("--dest", type=Path, default=Path("data/coding"))
    a = ap.parse_args()
    need(
        sha(a.excluded)
        == "893499bdc1027b7d99b0d26def91a48224a2e7687b173481f3dfc255c2dbe214",
        "Wrong exclusions",
    )
    excluded = {
        str(name)
        for ids in json.loads(a.excluded.read_bytes()).values()
        for name in ids
    }

    def rows(split):
        files = sorted(a.parquet.glob(split + "-*.parquet"))
        need(files, f"Missing {split} parquet")
        return split_rows(files, excluded)

    records = schedule(list(rows("train")))
    verify_plan(dict(codecontests=[dict(id=x["name"]) for x in records]))
    need(digest(records) == RECORD_HASH, "Training snapshot differs")
    held = list(append_unique(records, {k: rows(k) for k in ("valid", "test")}))
    a.dest.mkdir(exist_ok=True, parents=True)
    (a.dest / "records.json").write_bytes(raw(records))
    (a.dest / "held.json").write_bytes(raw(held))


if __name__ == "__main__":
    main()
