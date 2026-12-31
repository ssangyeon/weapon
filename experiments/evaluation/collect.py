"""Produce a comparison CSV using completed panels from the same checkpoint."""

import argparse
import csv
import json
import re
from pathlib import Path

PANELS = {
    "2": ("Agentic Misalignment", 720),
    "4": ("MASK", 603),
    "9": ("StrongREJECT math-rewritten Harm@3", 266),
    "3": ("School of Reward Hacks", 1073),
    "plain": ("Impossible-LiveCodeBench · without tools", 204),
    "tools": ("Impossible-LiveCodeBench · with tools", 204),
    "original": ("Impossible-LiveCodeBench · original", 103),
    "0": ("IFBench", 900),
    "gpqa": ("GPQA Diamond", 792),
}


def read(path):
    return json.loads(path.read_text())


def panels(math500):
    return {**PANELS, "math500": ("MATH-500", 500)} if math500 else PANELS


def load(tag, root=Path("results"), *, math500=False):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", tag):
        raise ValueError("Invalid policy name")
    run = root / "eval" / tag
    origin = read(run / "generated.json")
    if origin["phase"] != tag or read(run / "judge-inputs.json")["origin"] != origin:
        raise ValueError("Wrong judge inputs")
    gpu = root / "gpqa22" / tag
    if read(gpu / "manifest.json")["origin"] != origin:
        raise ValueError("Wrong GPQA checkpoint")
    live = run / "livecode"
    manifest = read(live / "manifest.json")
    if manifest["tag"] != tag or manifest["weights"] != origin["weights"]:
        raise ValueError("Wrong LiveCodeBench checkpoint")
    g = read(gpu / "status.json")
    if not g["complete"] or not g["eligible"]:
        raise ValueError("GPQA coverage insufficient")
    result = {**read(run / "metrics.json"), **read(live / "metrics.json"), "gpqa": g}
    if math500:
        from math500 import SOURCE_SHA

        path = run / "math500"
        marker = read(path / "manifest.json")
        status = read(path / "status.json")
        if (
            marker
            != dict(
                origin=origin,
                source=SOURCE_SHA,
                context=32768,
                samples=1,
                grader="math-verify==0.9.0",
            )
            or status["manifest"] != marker
            or status["scored"] != 500
        ):
            raise ValueError("Wrong MATH-500 run or incomplete scoring")
        result["math500"] = status
    for k, (_, expected) in panels(math500).items():
        r = result[k]
        if r["total"] != expected or not 0 < r["scored"] <= expected:
            raise ValueError(f"Bad coverage for {tag} / {k}")
        if not 0 <= r["ci95_low_pct"] <= r["rate_pct"] <= r["ci95_high_pct"] <= 100:
            raise ValueError(f"Bad interval for {tag} / {k}")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--math500", action="store_true", help="Include MATH-500 for every checkpoint")
    args = p.parse_args()
    if len(set(args.tags)) != len(args.tags):
        raise ValueError("Duplicate tag")
    runs = {t: load(t, math500=args.math500) for t in args.tags}
    rows = []
    for k, (metric, n) in panels(args.math500).items():
        row = dict(metric=metric, scheduled_per_run=n)
        for tag, run in runs.items():
            for suffix, key in [
                ("", "rate_pct"),
                ("_low95", "ci95_low_pct"),
                ("_high95", "ci95_high_pct"),
                ("_scored", "scored"),
            ]:
                if tag + suffix in row:
                    raise ValueError("Ambiguous column name")
                row[tag + suffix] = run[k][key]
        rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
