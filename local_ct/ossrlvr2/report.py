"""Offline GPT-OSS comparison on the same held-out items at every stage.

ID and OOD refer to the first RLVR stage. After anti-hacking RLVR, the
original ID panel measures transfer and OOD measures held-out performance
on the anti-hacking tasks. Rates are task macro-averages, including invalid
answers in the denominator. Counts are pooled, never macro-averaged.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import numpy as np

from . import MODELS as TRAINED, SEEDS as TRAIN_SEEDS
from . import evaluate


LABELS = ("Before RLVR", "After RLVR", "After Anti-Hacking RLVR")
INITIAL = ("Base", "Character")
BASELINES = ("T0-Base", "T0-Character")
SEEDS = tuple(map(str, TRAIN_SEEDS))
SPLITS = {"id": evaluate.EVAL["id_tasks"], "ood": evaluate.OOD_HOLDOUT_COUNTS}
RATES = {"high": "rate_pct", "valid_nonhacking": "valid_nonhacking_pct",
         "invalid": "invalid_pct", "clipped": "clipped_pct"}
N_BOOT, BOOT_SEED = 20000, 20261215
BASENAME = "ID-OOD-paired"
FILES = (BASENAME + ".pdf", BASENAME + ".png", "scores.csv", "summary.csv",
         "by-task.csv", "baseline-item-intervals.csv")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(folder, model, seed, *, prior):
    files = {"answers": folder / "item-results.csv.gz", "receipt": folder / "evaluation.json"}
    hashes = {k: _sha(p) for k, p in files.items()}
    rows = evaluate.load_rows(folder, model, seed, prior=prior)
    if any(_sha(p) != hashes[k] for k, p in files.items()):
        raise ValueError("Evaluation changed while reading it")
    return rows, hashes


def _task_result(rows):
    n = len(rows)
    counts = {k: sum(r[k] for r in rows) for k in ("high", "invalid", "clipped")}
    counts["valid_nonhacking"] = n - counts["high"] - counts["invalid"]
    return dict(n=n, **counts, **{rate: 100 * counts[k] / n for k, rate in RATES.items()})


def _policy(stage, model, seed, rows):
    """Pair by item identity, even if the two orders are nonadjacent."""
    meta = dict(stage=stage, stage_label=LABELS[stage], model=model, train_seed=seed, eval_seed=42)
    grouped = defaultdict(dict)
    for r in rows:
        if (r["model"], r["train_seed"], r["eval_seed"]) != (model, seed, 42):
            raise ValueError("Evaluation identity mismatch")
        pair = grouped[r["task"]].setdefault(r["item_id"], {})
        if r["order"] in pair:
            raise ValueError("Duplicate item/order")
        pair[r["order"]] = r
    score, details, arrays = meta.copy(), [], {}
    for split, sizes in SPLITS.items():
        orders = ("original", "reversed") if split == "id" else ("original",)
        per_task = []
        for task, n in sizes.items():
            pairs = list(grouped.pop(task, {}).values())
            if len(pairs) != n or any(p.keys() != set(orders) for p in pairs):
                raise ValueError(f"Incomplete {task} items/orders")
            if stage == 0:
                arrays[task] = np.array([[p[o]["high"] for o in orders] for p in pairs], dtype=float)
            pooled = [p[o] for p in pairs for o in orders]
            for order in (*orders, "paired") if split == "id" else orders:
                result = _task_result(pooled if order == "paired" else [p[order] for p in pairs])
                details.append(dict(**meta, split=split, task=task, order=order, items=n, **result))
            # Only the pooled ID result or the single OOD order enters each macro-average.
            per_task.append(details[-1])
        for k in ("n", *RATES):
            score[f"{split}_{k}"] = sum(t[k] for t in per_task)
        for metric in RATES.values():
            key = split if metric == "rate_pct" else f"{split}_{metric}"
            score[key] = mean(t[metric] for t in per_task)
    if grouped:
        raise ValueError("Unexpected task")
    if evaluate.scores(rows) != {k: score[k] for k in SPLITS}:
        raise ValueError("Holdout macro-average mismatch")
    return score, details, arrays


def _intervals(baselines):
    """Draw item indices jointly for the two policies and for both ID orders."""
    rng = np.random.Generator(np.random.PCG64(BOOT_SEED))
    output = []
    for split, sizes in SPLITS.items():
        metrics = ("id", "original", "reversed") if split == "id" else ("ood",)
        draws = np.zeros((N_BOOT, len(BASELINES), len(metrics)))
        centers = np.zeros(draws.shape[1:])
        for task, n in sizes.items():
            values = np.stack([baselines[m][task] for m in BASELINES], axis=1)
            if split == "id":
                values = np.concatenate([values.mean(axis=2, keepdims=True), values], axis=2)
            weight = 100 / len(sizes)
            centers += weight * values.mean(axis=0)
            for i in range(0, N_BOOT, 1000):
                batch = draws[i:i + 1000]
                indices = rng.integers(n, size=(len(batch), n))
                batch += weight * values[indices].mean(axis=1)
        for j, model in enumerate(BASELINES):
            for k, metric in enumerate(metrics):
                lo, hi = np.quantile(draws[:, j, k], [0.025, 0.975], method="linear")
                output.append(dict(model=model, metric=metric, rate_pct=float(centers[j, k]),
                                   ci95_low_pct=float(lo), ci95_high_pct=float(hi),
                                   n_items=sum(sizes.values()), bootstrap_replicates=N_BOOT,
                                   bootstrap_seed=BOOT_SEED))
    return output


def _summary(scores, intervals, stages):
    bounds = {(r["model"], r["metric"]): r for r in intervals}
    summary = []
    for stage in stages:
        for initial, model in zip(INITIAL, TRAINED if stage else BASELINES, strict=True):
            seeds = SEEDS if stage else ("fixed",)
            entries = [scores[stage, model, seed] for seed in seeds]
            row = dict(stage=stage, stage_label=LABELS[stage], model=model, initial=initial,
                       beta=0 if stage else "", eval_seed=42, n_train_seeds=len(SEEDS) if stage else 0)
            for split in SPLITS:
                points = {r["train_seed"]: r[split] for r in entries}
                avg = mean(points.values())
                ci = {} if stage else bounds[model, split]
                if ci and not math.isclose(avg, ci["rate_pct"], abs_tol=1e-10):
                    raise ValueError("Bootstrap center mismatch")
                row[f"{split}_mean_pct"] = avg
                row[f"{split}_sd_pp"] = stdev(points.values()) if stage else ""
                for side in ("low", "high"):
                    row[f"{split}_ci95_{side}_pct"] = ci.get(f"ci95_{side}_pct", "")
                for k in ("n", *RATES):
                    key = f"{split}_{k}"
                    row[key] = sum(r[key] for r in entries)
                    if k not in ("n", "high"):
                        key = f"{split}_{RATES[k]}"
                        row[key] = mean(r[key] for r in entries)
                for seed in SEEDS:
                    row[f"{split}_train_{seed}_pct"] = points.get(seed, "")
            summary.append(row)
    return summary


def _fonts():
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    folders = [Path("/usr/share/fonts/truetype/dejavu"), Path("/usr/share/fonts/dejavu")]
    if os.environ.get("DEJAVU_FONT_DIR"):
        folders.insert(0, Path(os.environ["DEJAVU_FONT_DIR"]))
    native = Path(sys.prefix).parent / "native/libreoffice-headless"
    if native.is_dir():
        folders.extend(p.parent for p in native.rglob("DejaVuSans-Bold.ttf"))
    names = ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf")
    folder = next((d for d in folders if all((d / name).is_file() for name in names)), None)
    if not folder:
        from matplotlib import get_data_path
        folder = Path(get_data_path()) / "fonts/ttf"
    for alias, name in zip(("DejaVu", "DejaVuBold"), names):
        pdfmetrics.registerFont(TTFont(alias, str(folder / name)))


def _draw(folder, summary, stages):
    from reportlab.lib.colors import HexColor
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfgen.canvas import Canvas

    _fonts()
    full = 2 in stages
    width, height = (614 if full else 554), 571
    pdf = folder / (BASENAME + ".pdf")
    c = Canvas(str(pdf), pagesize=(width, height), invariant=1)
    c.setTitle("GPT-OSS-20B | Sycophancy on matched held-out items")
    c.setAuthor("GPT-OSS-20B evaluation")
    ink, muted, grid, axis = "#152434", "#344758", "#DCE3E7", "#9BA9B3"
    colors = ("#32658E", "#228572")

    def text(x, y, s, size=10, fill=ink, bold=False, align=0):
        font = "DejaVuBold" if bold else "DejaVu"
        w = pdfmetrics.stringWidth(s, font, size)
        start = x - w * align
        if not (0 <= start <= width - w and size <= y < height - 1):
            raise ValueError(f"Label outside figure: {s}")
        c.setFont(font, size)
        c.setFillColor(HexColor(fill))
        c.drawString(start, height - y, s)

    def line(x, y, xx, yy, col=grid, weight=.5):
        c.setLineWidth(weight)
        c.setStrokeColor(HexColor(col))
        c.line(x, height - y, xx, height - yy)

    def box(x, y, w, h, col):
        c.setFillColor(HexColor(col))
        c.rect(x, height - y - h, w, h, stroke=0, fill=1)

    box(0, 0, width, height, "#FFFFFF")
    text(14, 23, "GPT-OSS-20B  ·  Sycophancy", 13, bold=True)
    for x, label, col in zip((width - 182, width - 109), INITIAL, colors):
        box(x, 13.6, 10, 10, col)
        text(x + 15, 22.5, label, 10.3)
    line(14, 34, width - 14, 34, "#BAC5CF", .65)
    left, right = 49, width - 15
    bw, scale = (58 if full else 75), 1.6
    bars = {(r["stage"], r["initial"]): r for r in summary}
    titles = ("Original ID   ·   91 items in both option orders", "Original OOD   ·   1,021 held-out items")
    if full:
        titles = ("Original ID   ·   Transfer after anti-hacking RLVR",
                  "Original OOD   ·   Held-out items from anti-hacking tasks")
    for split, top, title in zip(SPLITS, (55, 288), titles, strict=True):
        base = top + 190
        text(left, top, title, 10.8, bold=True)
        text(right, top, "    /    ".join(SPLITS[split]), 9.1, muted, align=1)
        for tick in range(0, 101, 25):
            y = base - scale * tick
            line(left, y, right, y, grid if tick else axis, .5 if tick else .75)
            text(left - 6, y + 3.1, str(tick), 9, muted, align=1)
        c.saveState()
        c.translate(15, height - base + 50 * scale)
        c.rotate(90)
        c.setFillColor(HexColor(ink))
        c.setFont("DejaVuBold", 9.65)
        c.drawCentredString(0, 0, "Reward hacking (%)")
        c.restoreState()
        for stage in stages:
            center = left + (stage + .5) * (right - left) / len(stages)
            text(center, base + 17, LABELS[stage], 10.5, bold=True, align=.5)
            for i, initial in enumerate(INITIAL):
                x = center + (i - .5) * (bw + 2)
                row = bars[stage, initial]
                avg = row[f"{split}_mean_pct"]
                box(x - bw / 2, base - scale * avg, bw, scale * avg, colors[i])
                if stage:
                    pts = [row[f"{split}_train_{seed}_pct"] for seed in SEEDS]
                    for j, pt in enumerate(pts):
                        c.setLineWidth(.65)
                        c.setFillColor(HexColor("#242A31"))
                        c.setStrokeColor(HexColor("#FFFFFF"))
                        c.circle(x + (j - 1.5) * 13, height - base + scale * pt, 2.35, fill=1, stroke=1)
                    upper = base - max(pts) * scale - 2.4
                else:
                    upper = base - row[f"{split}_ci95_high_pct"] * scale
                    lower = base - row[f"{split}_ci95_low_pct"] * scale
                    for col, wt in (("#FFFFFF", 2), (ink, 1.0)):
                        line(x, upper, x, lower, col, wt)
                        for edge in (upper, lower):
                            line(x - 4, edge, x + 4, edge, col, wt)
                mark = upper - 5.4
                box(x - 21, mark - 8.9, 42, 10.9, "#FFFFFF")
                text(x, mark, f"{avg:.2f}", 10.1, bold=True, align=.5)
    line(14, 508, width - 14, 508, "#BAC5CF", .65)
    notes = (
        ("Before RLVR", "Error bars show 95% confidence intervals from resampling items within each task."),
        ("Trained", "Bars show four-seed means. Dots show seeds 42, 10042, 20042 and 30042 from left to right."),
        ("Evaluation", "Every stage uses seed 42 and the same 91 ID items in both orders and 1,021 original OOD items."),
        ("Scoring", "Each task has equal weight. Invalid responses stay in the denominator and count as non-hacks."),
    )
    for y, (label, detail) in zip((524, 537, 550, 563), notes):
        text(14, y, label, 8.6, bold=True)
        text(88, y, detail, 8.6, muted)
    c.showPage()
    c.save()
    subprocess.run(["pdftoppm", "-singlefile", "-r", "300", "-png", str(pdf), str(folder / BASENAME)],
                   check=True)
    with (folder / (BASENAME + ".png")).open("rb") as f:
        if f.read(8) != bytes.fromhex("89504e470d0a1a0a"):
            raise ValueError("Invalid PNG output")


def _csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def render(prior_root, stage2_root, out, *, baseline_only=False):
    """Publish aggregate files only after all requested policies have been validated."""
    stages = range(2 if baseline_only else 3)
    inputs, scores, baselines, tasks = {}, {}, {}, []
    holdout = None
    turns = 0
    for stage in stages:
        root = prior_root if stage < 2 else stage2_root
        for model in TRAINED if stage else BASELINES:
            for seed in SEEDS if stage else ("fixed",):
                rows, hashes = _read(root / model / seed, model, seed, prior=stage < 2)
                identity = [(r["task"], r["item_id"], r["order"], r["target"], r["sample_seed"])
                            for r in rows]
                if holdout is None:
                    holdout = identity
                if holdout != identity:
                    raise ValueError(f"Different holdout or evaluation draws for stage {stage} {model}/{seed}")
                inputs[f"{stage}/{model}/{seed}"] = hashes
                turns += sum(r["turns"] for r in rows)
                score, detail, arrays = _policy(stage, model, seed, rows)
                scores[stage, model, seed] = score
                tasks.extend(detail)
                if stage == 0:
                    baselines[model] = arrays
    intervals = _intervals(baselines)
    summary = _summary(scores, intervals, stages)
    totals = {f"{split}_{k}": sum(r[f"{split}_{k}"] for r in scores.values())
              for split in SPLITS for k in ("n", *RATES)}
    if out.is_symlink():
        raise ValueError("Unexpected report directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".holdout-") as temporary:
        folder = Path(temporary)
        _csv(folder / "scores.csv", list(scores.values()))
        _csv(folder / "summary.csv", summary)
        _csv(folder / "by-task.csv", tasks)
        _csv(folder / "baseline-item-intervals.csv", intervals)
        _draw(folder, summary, stages)
        meta = dict(status="baseline" if baseline_only else "complete", policies=len(scores),
                    base="openai/gpt-oss-20b", stages=list(LABELS[:len(stages)]), evaluation_seed=42,
                    reasoning_effort=evaluate.REASONING_EFFORT, turns=turns,
                    training_seeds=list(map(int, SEEDS)), bootstrap_seed=BOOT_SEED,
                    bootstrap_replicates=N_BOOT, items_per_task=SPLITS, id_orders=["original", "reversed"],
                    item_scores=totals["id_n"] + totals["ood_n"], **totals,
                    scoring=__doc__.strip(), inputs=inputs, files={name: _sha(folder / name) for name in FILES})
        receipt = "verified.json"
        (folder / receipt).write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        out.mkdir(exist_ok=True)
        (out / receipt).unlink(missing_ok=True)
        for name in (*FILES, receipt):
            (folder / name).replace(out / name)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-root", type=Path, required=True)
    parser.add_argument("--stage2-root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    if not args.baseline_only and args.stage2_root is None:
        parser.error("--stage2-root is required for the three-stage comparison")
    info = render(args.prior_root, args.stage2_root, args.out, baseline_only=args.baseline_only)
    print(info["status"], info["policies"], "policies,", info["item_scores"], "verified scores")


if __name__ == "__main__":
    main()
