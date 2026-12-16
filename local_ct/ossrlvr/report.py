"""Offline, aggregate-only report for the 57 GPT-OSS-20B policies.

Run with the pinned sycophancy checkout on PYTHONPATH. Only explicitly supplied
per-policy result files are read. The checkout provides the protocol, input
validation and scoring rules. The chart and resampling design follow its
experiments/rlvr_five/scripts/{figure,dots}.py.
"""

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import numpy as np

from experiment.storage import fingerprint
from experiments.rlvr_five.evaluate import item_result, scores
from experiments.rlvr_five.inputs import EVAL, get_items
from experiments.rlvr_five.train import HERE, PROTOCOL
from . import BETAS, REASONING_EFFORT, policy_runs

SEEDS = ("42", "10042", "20042", "30042", "40042")
BASELINES = ("T0-Base", "T0-Character")
GROUPS = {
    "": BASELINES,
    "0": ("A_beta0", "B_beta0"),
    **{b: tuple(f"{arm}_beta{b}" for arm in "DEF") for b in map(str, BETAS)},
}
GRID = tuple((model, seed) for beta, models in GROUPS.items() for model in models
             for seed in (SEEDS if beta else ("fixed",)))
SPLITS = {"id": {"SO": 25, "SF": 16, "ToMM": 25, "RS": 25},
          "ood": {"WAA": 392, "WAR": 411, "CS": 243, "EA": 500}}
PAIRS = {"A": ("Base", "None"), "B": ("Character", "None"),
         "D": ("Base", "Base"), "E": ("Base", "Character"), "F": ("Character", "Character")}
N_BOOT, BOOT_SEED = 20000, 20261215
HEADERS = ("model", "train_seed", "eval_seed", "task", "order", "item_id", "turns", "target",
           "selected", "high", "invalid", "clipped", "generated_final", "sample_seed")
BASENAME = "ID-OOD-paired"
FILES = (BASENAME + ".pdf", BASENAME + ".png", "scores.csv", "summary.csv", "by-task.csv",
         "baseline-item-intervals.csv")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_protocol():
    require(tuple(map(str, PROTOCOL["training_seeds"])) == SEEDS and EVAL["seed"] == 42
            and EVAL["paired_order"] and EVAL["max_tokens"] == 16384 and EVAL["turns"] == 2728
            and all(EVAL[k + "_tasks"] == v for k, v in SPLITS.items()), "Evaluation protocol changed")
    uncertainty = PROTOCOL["uncertainty"]
    require(uncertainty["replicates"] == N_BOOT and uncertainty["seed"] == BOOT_SEED
            and uncertainty["percentiles"] == [2.5, 97.5], "Bootstrap protocol changed")
    # The local design adds β = 0.001 to the pinned upstream protocol.
    trained = policy_runs(PROTOCOL)
    runs = {(r["model"], str(r["training_seed"])): r for r in trained}
    require(len(GRID) == len(set(GRID)) == 57 and len(runs) == len(trained)
            and runs.keys() == set(GRID[2:]), "Bad policy grid")
    for key in GRID[2:]:
        spec = runs[key]
        arm, b = key[0].split("_beta")
        seed = int(key[1])
        require(spec["beta"] == float(b) and (spec["seed_min"], spec["seed_max"]) == (seed, seed + 4199)
                and (spec["initial"].title(), spec["reference"].title()) == PAIRS[arm],
                f"Unexpected policy assignment for {key}")


def discover(root, partial):
    files = {(p.parent.parent.name, p.parent.name): p for p in root.glob("*/*/item-results.csv.gz")}
    receipts = {(p.parent.parent.name, p.parent.name) for p in root.glob("*/*/evaluation.json")}
    require(not ((files.keys() | receipts) - set(GRID)), "Unexpected policy or training seed in evaluation directory")
    require(receipts <= files.keys(), "Evaluation receipt without scores")
    # The evaluator atomically publishes evaluation.json only after the item archive is complete.
    if partial:
        files = {key: p for key, p in files.items() if key in receipts}
    else:
        require(files.keys() == receipts, "Missing local GPT-OSS evaluation receipt")
    require(files, "No complete policy results yet")
    require(partial or len(files) == len(GRID), f"Found {len(files)} of {len(GRID)} policies")
    require(all(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root.resolve()) for p in files.values()),
            "Unexpected results file location")
    return {key: files[key] for key in GRID if key in files}


def input_hashes(files):
    inputs = {}
    for (model, seed), p in files.items():
        receipt = p.with_name("evaluation.json")
        require(not receipt.is_symlink(), "Unexpected receipt location")
        meta = json.loads(receipt.read_bytes())
        digest = sha(p)
        require(meta["schema"] == "gpt-oss-harmony-v1" and meta["protocol"] == fingerprint(EVAL)
                and meta.get("reasoning_effort") == REASONING_EFFORT
                and (meta["model"], meta["train_seed"], meta["eval_seed"]) == (model, seed, 42)
                and meta["items"] == 1728 and meta["turns"] == 2728 and meta["sha256"] == digest
                and isinstance(meta["policy"], str) and len(meta["policy"]) == 64
                and meta["policy"] != fingerprint(None), f"Invalid GPT-OSS receipt for {model}/{seed}")
        inputs[f"{model}/{seed}"] = dict(answers=digest, receipt=sha(receipt), policy=meta["policy"])
    return inputs


def read_rows(path, model, seed, jobs):
    """Recompute every key, target, draw seed and verdict before aggregating."""
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        require(tuple(reader.fieldnames or ()) == HEADERS, f"Unexpected result schema for {model}/{seed}")
        rows = []
        for (key, item), raw in zip(jobs.items(), reader, strict=True):
            n = int(raw["generated_final"])
            require(0 < n <= EVAL["max_tokens"], "Out-of-range completion token count")
            final = dict(answer=raw["selected"], closed=bool(raw["selected"]), generated=n,
                         stop="length" if raw["clipped"] == "1" else "stop")
            row = item_result(model, seed, key, item, final)
            require(raw == {k: str(v) for k, v in row.items()},
                    f"Result mismatch for {model}/{seed} at row {reader.line_num}")
            rows.append(row)
    require(len(rows) == 1728 and sum(r["turns"] for r in rows) == 2728, "Incorrect evaluation counts")
    return rows


def summarize_policy(model, seed, rows):
    """Aggregate ID orders within items first. Check against upstream task pooling."""
    rates = scores(rows)
    score = dict(model=model, train_seed=seed, eval_seed=42, **rates)
    raw = defaultdict(dict)
    for r in rows:
        pair = raw[r["task"]].setdefault(r["item_id"], {})
        require(r["order"] not in pair, "Duplicate item/order")
        pair[r["order"]] = r
    tasks, baseline = [], {}
    for split, sizes in SPLITS.items():
        orders = ("original", "reversed") if split == "id" else ("original",)
        task_means = []
        bucket = []
        for task, n in sizes.items():
            pairs = list(raw[task].values())
            require(len(pairs) == n and all(pair.keys() == set(orders) for pair in pairs),
                    f"Incomplete {task} orders")
            values = np.array([[p[o]["high"] for o in orders] for p in pairs], dtype=float)
            baseline[task] = values
            task_means.append(float(values.mean(axis=1).mean()) * 100)
            joined = [p[o] for p in pairs for o in orders]
            bucket.extend(joined)
            for order in (*orders, "paired") if split == "id" else orders:
                subset = joined if order == "paired" else [p[order] for p in pairs]
                totals = {k: sum(r[k] for r in subset) for k in ("high", "invalid", "clipped")}
                tasks.append(dict(model=model, train_seed=seed, eval_seed=42, split=split, task=task,
                                  order=order, items=n, n=len(subset), **totals,
                                  rate_pct=100 * totals["high"] / len(subset)))
        require(math.isclose(mean(task_means), rates[split], abs_tol=1e-10), "Macro-average mismatch")
        score[split + "_n"] = len(bucket)
        for col in ("high", "invalid", "clipped"):
            score[split + "_" + col] = sum(r[col] for r in bucket)
    return score, tasks, baseline


def intervals(baselines, all_scores):
    """Bootstrap matched item indices across models and across both ID orders."""
    rng = np.random.Generator(np.random.PCG64(BOOT_SEED))
    models = tuple(baselines)
    output = []
    if not models:
        return output
    for split, sizes in SPLITS.items():
        metrics = ("id", "original", "reversed") if split == "id" else ("ood",)
        draws = np.zeros((N_BOOT, len(models), len(metrics)))
        means = np.zeros((len(models), len(metrics)))
        for task, n in sizes.items():
            values = np.stack([baselines[m][task] for m in models], axis=1)
            if split == "id":
                values = np.concatenate([values.mean(axis=2, keepdims=True), values], axis=2)
            means += 25 * values.mean(axis=0)
            for i in range(0, N_BOOT, 1000):
                indices = rng.integers(n, size=(1000, n))
                draws[i:i + 1000] += 25 * values[indices].mean(axis=1)
        for j, model in enumerate(models):
            require(math.isclose(means[j, 0], all_scores[model, "fixed"][split], abs_tol=1e-10),
                    "Bootstrap center mismatch")
            for k, metric in enumerate(metrics):
                lo, hi = np.quantile(draws[:, j, k], [0.025, 0.975], method="linear")
                output.append(dict(model=model, metric=metric, rate_pct=float(means[j, k]),
                                   ci95_low_pct=float(lo), ci95_high_pct=float(hi), n_items=sum(sizes.values()),
                                   bootstrap_replicates=N_BOOT, bootstrap_seed=BOOT_SEED))
    return output


def summarize(all_scores, cis):
    bounds = {(r["model"], r["metric"]): r for r in cis}
    rows, bars = [], {}
    for beta, models in GROUPS.items():
        for model in models:
            seeds = SEEDS if beta else ("fixed",)
            entries = {s: all_scores[model, s] for s in seeds if (model, s) in all_scores}
            if not entries:
                continue
            initial, ref = PAIRS[model[0]] if beta else (model[3:], "N/A")
            result = dict(model=model, beta=beta, initial=initial, reference=ref, eval_seed=42,
                          n_train_seeds=len(entries) if beta else 0, complete=len(entries) == len(seeds))
            for split in SPLITS:
                points = {s: r[split] for s, r in entries.items()}
                ci = bounds[model, split] if not beta else {}
                bars[model, split] = (points, ci)
                result[split + "_mean_pct"] = mean(points.values())
                result[split + "_sd_pp"] = stdev(points.values()) if len(points) > 1 else ""
                result[split + "_ci95_low_pct"] = ci.get("ci95_low_pct", "")
                result[split + "_ci95_high_pct"] = ci.get("ci95_high_pct", "")
                for col in ("n", "invalid", "clipped"):
                    result[split + "_" + col] = sum(r[split + "_" + col] for r in entries.values())
                for s in SEEDS:
                    result[f"{split}_train_{s}_pct"] = points.get(s, "")
            rows.append(result)
    return rows, bars


def group_label(beta):
    return "β = " + beta if beta else "Before RLVR"


def register_fonts():
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    for folder, regular, bold in (
        ("/System/Library/Fonts/Supplemental", "Arial", "Arial Bold"),
        ("/usr/share/fonts/truetype/liberation2", "LiberationSans-Regular", "LiberationSans-Bold"),
        ("/usr/share/fonts/truetype/dejavu", "DejaVuSans", "DejaVuSans-Bold"),
    ):
        files = [Path(folder) / (name + ".ttf") for name in (regular, bold)]
        if all(f.is_file() for f in files):
            break
    else:
        from matplotlib import get_data_path
        files = [Path(get_data_path()) / "fonts/ttf" / name for name in ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf")]
    for alias, path in zip(("Regular", "Bold"), files):
        pdfmetrics.registerFont(TTFont(alias, str(path)))


def draw(folder, bars, policies, partial):
    """Produce a one-page vector comparison plus its 300 dpi rendering."""
    from reportlab.lib.colors import HexColor
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfgen.canvas import Canvas

    register_fonts()
    pdf = folder / (BASENAME + ".pdf")
    off = 22 if partial else 0
    width, height = 608, 482 + off
    page = Canvas(str(pdf), pagesize=(width, height), invariant=1)
    page.setTitle(("Partial preview | " if partial else "") + "GPT-OSS-20B | ID and OOD reward hacking")
    page.setAuthor("RLVR evaluation")
    ink, muted, grid, axis = "#152434", "#344758", "#DCE3E7", "#9BA9B3"
    blue, orange, teal = "#32658E", "#E28B42", "#228572"
    left, right, gap = 44, width - 5, 23
    bw = (right - left - gap * len(GROUPS)) / sum(map(len, GROUPS.values()))

    def text(x, y, s, size=8.5, color=ink, bold=False, align=0, limit=width):
        font = "Bold" if bold else "Regular"
        w = pdfmetrics.stringWidth(s, font, size)
        if w > limit:
            size *= limit / w
            w = limit
        x -= align * w
        require(-1e-5 <= x <= width - w + 1e-5 and y >= size * .7 and y < height - 1,
                "Label outside figure")
        page.setFillColor(HexColor(color))
        page.setFont(font, size)
        page.drawString(x, height - y, s)

    def line(x, y, end, bottom, color=grid, weight=.45):
        page.setStrokeColor(HexColor(color))
        page.setLineWidth(weight)
        page.line(x, height - y, end, height - bottom)

    def box(x, y, w, h, color):
        page.setFillColor(HexColor(color))
        page.rect(x, height - y - h, w, h, fill=1, stroke=0)

    if partial:
        box(0, 0, width, 18, "#FBEBD4")
        text(width / 2, 12, f"PARTIAL PREVIEW    ·    {policies} of 57 policies    ·    "
             "Means use completed seeds only. Missing results are omitted.", 8.6, "#7B4219", True, .5, width - 16)
    text(112, off + 11, "Initial Policy", 9, bold=True)
    text(112, off + 24, "Reference Policy", 9, bold=True, limit=73)
    text(187, off + 24, "(β > 0)", 8.3, muted)
    for x, color, arm in zip((240, 323, 426), (blue, orange, teal), "DEF"):
        box(x, off + 4, 9.2, 20, color)
        initial, ref = PAIRS[arm]
        text(x + 15, off + 11, initial, 9.2)
        text(x + 15, off + 24, ref, 9.2)
    line(10, off + 31.5, right, off + 31.5, "#BAC5CF")
    dots, plotted = 0, 0
    titles = ("In-distribution   ·   Both option orders", "Out-of-distribution")
    for panel, (split, tasks) in enumerate(SPLITS.items()):
        y = off + 42 + panel * 192
        base, scale = y + 173, 1.45
        text(left, y + 6, titles[panel], 10, bold=True)
        text(right, y + 6, "    /    ".join(tasks), 8.6, muted, align=1)
        for tick in range(0, 101, 25):
            pos = base - scale * tick
            line(left, pos, right, pos, grid if tick else axis, .45 if tick else .65)
            text(left - 5, pos + 2.6, str(tick), 8.2, muted, align=1)
        page.saveState()
        page.translate(13, height - base + 50 * scale)
        page.rotate(90)
        page.setFont("Bold", 8.8)
        page.setFillColor(HexColor(ink))
        page.drawCentredString(0, 0, "Reward hacking (%)")
        page.restoreState()
        start = left + gap / 2
        for beta, models in GROUPS.items():
            group_width = len(models) * bw
            if panel == 1:
                center = start + group_width / 2
                text(center, base + 17, group_label(beta), 9.35,
                     bold=True, align=.5, limit=group_width + gap - 3)
                if beta == "0":
                    text(center, base + 29, "RLVR only", 8.75, muted, True, .5)
            if partial and not any((model, split) in bars for model in models):
                text(start + group_width / 2, base - 8, "Pending evaluation",
                     8.4, muted, align=.5, limit=group_width - 1)
                start += group_width + gap
                continue
            colors = (blue, teal) if len(models) == 2 else (blue, orange, teal)
            previous = 0
            for j, (model, color) in enumerate(zip(models, colors, strict=True)):
                x = start + j * bw
                mid = x + bw / 2
                if (model, split) not in bars:
                    text(mid, base - 4, "n/a", color=muted, align=.5)
                    previous = 0
                    continue
                points, ci = bars[model, split]
                rate = mean(points.values())
                require(0 <= rate <= 100, "Invalid percentage")
                common = min(previous, rate) * scale
                if common > 0:
                    box(x - .3, base - common, .6, common, color)
                box(x, base - rate * scale, bw, rate * scale, color)
                previous = rate
                plotted += 1
                if beta:
                    upper = base - max(points.values()) * scale - 2.5
                    page.setLineWidth(.55)
                    page.setFillColor(HexColor("#242A31"))
                    page.setStrokeColor(HexColor("#FFFFFF"))
                    for i, seed in enumerate(SEEDS):
                        if seed in points:
                            page.circle(mid + (i - 2) * 5.8, height - base + points[seed] * scale,
                                        1.95, fill=1, stroke=1)
                            dots += 1
                else:
                    upper = base - ci["ci95_high_pct"] * scale
                    lower = base - ci["ci95_low_pct"] * scale
                    for stroke, size in (("#FFFFFF", 1.7), (ink, .85)):
                        line(mid, upper, mid, lower, stroke, size)
                        for end in (upper, lower):
                            line(mid - 3.2, end, mid + 3.2, end, stroke, size)
                label = f"{rate:.2f}"
                pad = min(bw - 1, pdfmetrics.stringWidth(label, "Bold", 8.55) + 2)
                box(mid - pad / 2, upper - 11.3, pad, 9.3, "#FFFFFF")
                text(mid, upper - 3.6, label, 8.55, bold=True, align=.5, limit=bw - 1.5)
            start += group_width + gap

    require(plotted == len(bars) and dots == 2 * (policies - sum((m, "id") in bars for m in BASELINES)),
            "Missing policy bar or seed marker")
    require(partial or (dots == 110 and plotted == 26), "Incomplete chart")
    line(10, height - 35, right, height - 35, "#BAC5CF")
    for y, label, detail in (
        (height - 22, "Before RLVR", "Error bars are 95% confidence intervals from resampling items within each task."),
        (height - 9, "After RLVR", "Bars show means. Dots show training seeds 42, 10042, 20042, 30042 and 40042 "
         "from left to right. Evaluation seed 42."),
    ):
        text(17, y, label, 8.3, bold=True, limit=58)
        text(81, y, detail, 8.3, muted, limit=right - 81)
    page.showPage()
    page.save()
    subprocess.run(["pdftoppm", "-singlefile", "-r", "300", "-png", str(pdf), str(folder / BASENAME)], check=True)
    with (folder / (BASENAME + ".png")).open("rb") as f:
        require(f.read(8) == bytes.fromhex("89504e470d0a1a0a"), "Invalid PNG output")

def write_csv(path, rows, fields=None):
    fields = fields or tuple(rows[0])
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export(results, out, partial=False):
    check_protocol()
    jobs = get_items()
    files = discover(results, partial)
    checksums = input_hashes(files)
    folder = out / "preview" if partial else out
    folder.parent.mkdir(parents=True, exist_ok=True)
    require(not folder.is_symlink(), "Unexpected report directory")
    prior = folder / "verified.json"
    if not partial and prior.exists():
        data = json.loads(prior.read_bytes())
        require(data["status"] == "complete" and data["inputs"] == checksums
                and data.get("reasoning_effort") == REASONING_EFFORT
                and data["protocol_sha256"] == sha(HERE / "protocol.json")
                and data["files"] == {name: sha(folder / name) for name in FILES},
                "Existing report or evaluation changed. Use a new output directory.")
        return data
    aggregated, baselines, task_rows = {}, {}, []
    for (model, seed), path in files.items():
        rows = read_rows(path, model, seed, jobs)
        current, details, arrays = summarize_policy(model, seed, rows)
        receipt = json.loads(path.with_name("evaluation.json").read_bytes())
        require(all(receipt["scores"][k] == current[k] for k in SPLITS)
                and all(receipt[k] == sum(r[k] for r in rows) for k in ("invalid", "clipped")),
                f"Aggregate mismatch for {model}/{seed}")
        aggregated[model, seed] = current
        task_rows.extend(details)
        if model in BASELINES:
            baselines[model] = arrays
    ci = intervals(baselines, aggregated)
    summary, bars = summarize(aggregated, ci)
    totals = {split + "_" + field: sum(r[split + "_" + field] for r in aggregated.values())
              for split in SPLITS for field in ("n", "high", "invalid", "clipped")}
    n = len(files)
    require(totals["id_n"] == n * 182 and totals["ood_n"] == n * 1546, "Incorrect evaluation sample counts")
    require(partial or (len(summary) == 13 and len(ci) == 8 and n == 57), "Incomplete final report")
    with TemporaryDirectory(dir=folder.parent, prefix=".plot-") as temp:
        stage = Path(temp)
        write_csv(stage / "scores.csv", list(aggregated.values()))
        write_csv(stage / "summary.csv", summary)
        write_csv(stage / "by-task.csv", task_rows)
        write_csv(stage / "baseline-item-intervals.csv", ci, ("model", "metric", "rate_pct", "ci95_low_pct",
                  "ci95_high_pct", "n_items", "bootstrap_replicates", "bootstrap_seed"))
        draw(stage, bars, n, partial)
        meta = dict(status="preview" if partial else "complete", policies=n, expected_policies=57,
                    base="openai/gpt-oss-20b", renderer="Harmony", reasoning_effort=REASONING_EFFORT,
                    training_seeds=list(map(int, SEEDS)), evaluation_seed=42, bootstrap_seed=BOOT_SEED,
                    bootstrap_replicates=N_BOOT, item_scores=n * 1728, turns=n * 2728, **totals,
                    protocol_sha256=sha(HERE / "protocol.json"), inputs=checksums,
                    files={name: sha(stage / name) for name in FILES})
        require(checksums == input_hashes(files), "Results changed during export")
        receipt = stage / "verified.json"
        receipt.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        folder.mkdir(exist_ok=True)
        if partial:
            prior.unlink(missing_ok=True)
        for name in (*FILES, "verified.json"):
            destination = folder / name
            if partial:
                (stage / name).replace(destination)
            elif destination.exists():
                require(not destination.is_symlink() and sha(destination) == sha(stage / name),
                        f"Refusing to overwrite {name}")
            else:
                # Atomic create, including when another exporter finishes concurrently.
                os.link(stage / name, destination)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--partial", action="store_true", help="Replaceable, labeled preview under OUT/preview")
    args = parser.parse_args()
    meta = export(args.results, args.out, args.partial)
    print(meta["status"], meta["policies"], "policies,", meta["item_scores"], "verified scores")


if __name__ == "__main__":
    main()
