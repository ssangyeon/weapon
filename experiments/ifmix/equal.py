"""Build the 192-step equal mixture from three verified datasets."""

from pathlib import Path as P
import gzip
import json
import random
import hashlib
import shutil


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    src = P("runtime/ifmix50")

    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    def read_rows(path):
        with path.open() as stream:
            yield from map(json.loads, stream)

    def checked(d):
        m = json.loads((d / "manifest.json").read_bytes())
        for f, h in m["sha"].items():
            assert sha(d / f) == h
        return json.loads((d / "order.json").read_bytes()), read_rows(d / "train.jsonl")

    old, rows = checked(src / "data")
    seq = {"if": iter((x, r) for x, r in zip(old, rows, strict=True) if x[0] == "if")}
    for dom in ["math", "code"]:
        d = P("runtime/dolci_" + dom + "/data")
        order, rows = checked(d)
        assert order[:3072] == [x for x in old if x[0] == dom]
        seq[dom] = zip(order, rows, strict=True)
    oldbank = json.loads(gzip.decompress(P("runtime/dolci_code/data/tests.json.gz").read_bytes()))
    data = P("runtime/ifmix33/data")
    data.mkdir(parents=True, exist_ok=False)
    bank = {}
    schedule = []
    rng = random.Random(20261005)
    with open(data / "train.jsonl", "w") as fp:
        for step in range(192):
            slots = ["if", "math", "code"] * 32
            rng.shuffle(slots)
            for dom in slots:
                key, r = next(seq[dom])
                i = len(schedule)
                e = r["extra_info"]
                assert key[0] == r["data_source"] == dom
                if dom == "code":
                    j = r["reward_model"]["ground_truth"]
                    assert j == str(e["index"])
                    bank[str(i)] = oldbank[j]
                    r["reward_model"]["ground_truth"] = str(i)
                e.update(index=i, round=step)
                schedule.append(key)
                print(json.dumps(r, ensure_ascii=False, separators=(",", ":")), file=fp)
    assert len(set(map(tuple, schedule))) == 18432 and len(bank) == 6144
    (data / "tests.json.gz").write_bytes(gzip.compress(json.dumps(bank).encode(), mtime=0))
    (data / "order.json").write_text(json.dumps(schedule))
    shutil.copyfile(src / "data/val.jsonl", data / "val.jsonl")
    (data / "manifest.json").write_text(
        json.dumps(
            dict(
                seed=20261005,
                counts={"if": 32, "math": 32, "code": 32},
                sources={
                    x: sha(P("runtime") / x / "data/manifest.json")
                    for x in ("ifmix50", "dolci_math", "dolci_code")
                },
                sha={
                    f: sha(data / f)
                    for f in ("train.jsonl", "val.jsonl", "order.json", "tests.json.gz")
                },
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
