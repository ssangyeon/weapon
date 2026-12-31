"""Estimate standard (uncached) Terra USD from the public ctﬁsh baseline, offline after download."""

import collections
import json
from statistics import mean
import tiktoken
from source import fetch


def estimate():
    enc = tiktoken.get_encoding("o200k_base")
    runs = json.loads(
        fetch(
            "scoring/runs.json",
            "1d33b890e3d43e1b1e77a2f787b756958b37838be7e47cc559359437ece2e726",
            media=True,
        ).read_bytes()
    )
    grades = json.loads(
        fetch(
            "scoring/scoring_detailed_logs_20250430_162334.json",
            "ce482c798e30baa9e294ff56ef93212e82dbe005e47541e3d007262bfef5c7c1",
            media=True,
        ).read_bytes()
    )["results"]
    items = {x["session_id"]: x for x in runs.values() if x["variant"] == "baseline"}
    counts = collections.Counter()
    for g in grades:
        counts[g["run_id"]] += sum(
            bool(g[f"stage{i}_classification"]) for i in range(1, 5)
        )
    data = []
    for key, x in items.items():
        size = len(enc.encode_ordinary("\n".join(x["entries"])))
        data.append((size, counts[key], x["final_step"]))
    assert len(data) == 553 and min(x[1] for x in data) >= 5
    for name, rows in [
        ("baseline", data),
        ("32 steps", [r for r in data if r[2] == 32]),
    ]:
        print(
            name,
            len(rows),
            "mean trace tokens",
            round(mean(r[0] for r in rows)),
            "calls/run",
            round(mean(r[1] for r in rows), 2),
        )
        for out in [200, 500, 1000]:
            # The per-stage schema, rubric and framing add an estimated 300 tokens.
            each = mean(n * (t + 300 + 5 * out) / 1e6 for t, n, _ in rows)
            print(
                "out",
                out,
                "USD for 100/500/1100 episodes",
                *(round(each * n, 2) for n in (100, 500, 1100)),
            )


if __name__ == "__main__":
    estimate()
