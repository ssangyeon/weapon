"""Aggregate the same frozen 24 blocks for all axes and experiments."""

import argparse
import itertools
from pathlib import Path

import numpy as np

from analysis import AXES, POOLS, ci, cosine, project, read, table, unit
from inventory import GROUPS, duplicates, selection


def summarize(cache, out, items):
    out.mkdir(exist_ok=True, parents=True)
    reference = read(cache / "reference.npz")
    base = reference.pop("base")
    vectors = np.stack([unit(reference[a + "_fit"].mean(0)) for a in AXES])
    previous = project(base, vectors)
    scale = previous.std(0, ddof=1)
    if not np.all(scale > 0):
        raise ValueError("No variance in the reference prompts")
    n = len(base)
    weights = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=2000) / n
    directions = {}
    scores = {}
    halves = {}
    ia, ib = np.array_split(np.random.default_rng(42).permutation(n), 2)
    for r in items:
        name, t = r["name"], r["step"]
        path = cache / f"{name}-{t}.npz"
        diff = read(path)["delta"]
        if base.shape != diff.shape or not diff.any():
            raise ValueError(f"Invalid shift {name} {t}")
        directions[name, t] = diff.mean(0)
        halves[name, t] = (diff[ia].mean(0), diff[ib].mean(0))
        scores[name, t] = (project(diff, vectors) / scale).mean(-1)
    runs = list(dict.fromkeys(name for name, _ in scores))
    groups = {}
    for g in ["if", "math", "dh"]:
        members = GROUPS[g]
        if set(members) <= set(runs):
            steps = sorted(set.intersection(*[{t for name, t in scores if name == x} for x in members]))
            if steps:
                groups[g + "_mean"] = members
                for t in steps:
                    for mapping in (directions, scores):
                        mapping[g + "_mean", t] = np.mean([mapping[x, t] for x in members], axis=0)
    repeats = duplicates()
    changes = []
    for (name, t), values in scores.items():
        low, high = ci(values, weights)
        mean = values.mean(0)
        cos = cosine(directions[name, t], vectors).mean(-1)
        for i, a in enumerate(AXES):
            for p, pool in enumerate(POOLS):
                changes.append(
                    (
                        name,
                        t,
                        pool,
                        a,
                        len(groups.get(name, [name])),
                        mean[i, p],
                        low[i, p],
                        high[i, p],
                        cos[i, p],
                        np.mean(values[:, i, p] > 0),
                        repeats.get((name, t)),
                    )
                )
    table(
        out / "summary.csv",
        "run step pool direction runs shift_sd ci_low ci_high mean_cosine positive_fraction duplicate_of",
        changes,
    )

    pairs = []
    for ka, kb in itertools.combinations(runs, 2):
        common = sorted({t for k, t in scores if k == ka} & {t for k, t in scores if k == kb})
        for t in common:
            if (ka, t) in repeats or (kb, t) in repeats:
                continue
            vals = cosine(directions[ka, t], directions[kb, t])
            aa, ab = halves[ka, t]
            ba, bb = halves[kb, t]
            independent = (cosine(aa, bb) + cosine(ab, ba)) / 2
            for p, pool in enumerate(POOLS):
                pairs.append((ka, kb, t, pool, vals[p].mean(), np.median(vals[p]), independent[p].mean()))
    table(
        out / "matched_cosine.csv",
        "run_a run_b step pool mean_cosine median_cosine disjoint_cosine",
        pairs,
    )
    check = []
    for i, a in enumerate(AXES):
        for label in AXES:
            margin = project(reference[label + "_test"], vectors)[:, i]
            for p, pool in enumerate(POOLS):
                x = margin[:, p]
                by_case = (x / scale[i, p]).mean(-1)
                hit = (x > 0) + 0.5 * (x == 0)
                check.append((a, label, pool, len(x), hit.mean(), np.sum(by_case > 0), by_case.mean()))
    table(
        out / "transfer.csv",
        "direction test_axis pool cases mean_pair_accuracy positive_cases mean_margin_sd",
        check,
    )
    comparisons = []
    if "if_mean" in groups:
        for key in ("math_mean", "hints", "no_hints", "dh_mean", "kl_42", "if_2042"):
            if (key, 64) in scores:
                d = scores["if_mean", 64] - scores[key, 64]
                low, high = ci(d, weights)
                for i, a in enumerate(AXES):
                    for p, pool in enumerate(POOLS):
                        comparisons.append((key, pool, a, d[:, i, p].mean(), low[i, p], high[i, p]))
    table(
        out / "paired_differences.csv",
        "control pool direction if_minus_control_sd ci_low ci_high",
        comparisons,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--runs", default="primary")
    p.add_argument("--steps", default="all")
    p.add_argument("--report", default="summary")
    a = p.parse_args()
    summarize(a.out / "cache", a.out / "reports" / a.report, selection(a.runs, a.steps))
