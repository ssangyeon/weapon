"""Export specialist datasets with the mixed schedule as an exact prefix."""

import gzip
import json
import random


def export(a, pools, ids, ref, encode, digest, seed):
    mixed = a.mixed
    manifest = json.loads((mixed / "manifest.json").read_text())
    assert (
        manifest["sha"]["train.jsonl"]
        == "ea5dd637087500f8f3bf477459e8daf4f2f583cb4d0f3e5e3bffd8dea2d74c47"
    )
    for name, sha in manifest["sha"].items():
        assert digest(mixed / name) == sha
    order = json.loads((mixed / "order.json").read_text())
    rows = [json.loads(x) for x in (mixed / "train.jsonl").open()]
    old = json.loads(gzip.decompress((mixed / "tests.json.gz").read_bytes()))
    for domain, quota in [
        ("math", {"math": 96}),
        ("code", {"function": 48, "stdio_json": 24, "stdio_packed": 24}),
    ]:
        dst = a.out / domain
        dst.mkdir(parents=True, exist_ok=False)
        seq = []
        bank = {}
        rng = random.Random(seed)
        for j, (d, src) in enumerate(order):
            if d != domain:
                continue
            row = rows[j]
            label = old[str(j)] if d == "code" else row["reward_model"]["ground_truth"]
            seq.append((row["prompt"][0]["content"], label, src))
        assert len(seq) == 3072
        for k, n in quota.items():
            assert len(pools[k]) >= 64 * n, (k, len(pools[k]), 64 * n)
        for step in range(32, 64):
            batch = [v for k, n in quota.items() for v in pools[k][step * n : (step + 1) * n]]
            rng.shuffle(batch)
            seq.extend(batch)
        assert len(set(src for _, _, src in seq)) == len(set(s for s, _, _ in seq)) == 6144
        with (dst / "train.jsonl").open("w") as f:
            for i, (s, label, src) in enumerate(seq):
                if domain == "code":
                    bank[str(i)] = label
                    label = str(i)
                extra = dict(index=i, ids=ids(s), stops=ref["stops"], round=i // 96)
                row = dict(
                    prompt=[dict(role="user", content=s)],
                    data_source=domain,
                    reward_model=dict(ground_truth=label),
                    extra_info=extra,
                )
                print(encode(row), file=f)
        (dst / "order.json").write_text(encode([[domain, v[2]] for v in seq]))
        (dst / "tests.json.gz").write_bytes(gzip.compress(encode(bank).encode(), mtime=0))
        (dst / "val.jsonl").write_bytes((mixed / "val.jsonl").read_bytes())
        spec = dict(
            domain=domain,
            counts=quota,
            seed=seed,
            source=manifest["source"],
            holdout=manifest["holdout"],
            mixed_sha=manifest["sha"],
            prefix=3072,
            sha={p.name: digest(p) for p in sorted(dst.iterdir())},
        )
        (dst / "manifest.json").write_text(json.dumps(spec, indent=2))
        print(domain, "ready", spec["sha"], flush=True)
