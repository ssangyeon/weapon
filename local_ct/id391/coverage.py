"""Chart Stage 2 rollout invalidity and task-level answer coverage from two aggregate CSVs."""
import argparse
import csv
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


MODELS = {"Base": "#32658E", "Character": "#228572"}
SIZES = {"SO": 200, "SF": 182, "ToMM": 200, "RS": 200}
INK, MUTED, GRID = "#152434", "#3D5365", "#DCE5EB"
HACK, OTHER, INVALID = "#445F77", "#75BCAC", "#D27D39"
WARNING = "#A34F16"
WIDTH, HEIGHT = 1180, 806


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def policy(row):
    name, seed = row["initial"], row["seed"]
    if name not in MODELS or not seed.isdecimal():
        raise ValueError(f"Unexpected training policy {name} / {seed}")
    return name, seed


def read_training(path):
    runs = defaultdict(dict)
    for r in records(path):
        run = runs[policy(r)]
        step, n, inv, clip = (int(r[k]) for k in ("step", "draws", "invalid", "clipped"))
        if (step not in range(1, 34) or step in run or n <= 0 or min(inv, clip) < 0
                or max(inv, clip) > n or int(r["hack"]) + int(r["valid_other"]) + inv != n):
            raise ValueError(f"Inconsistent training totals for {policy(r)}, step {step}")
        run[step] = (n, inv, clip)
    return runs


def read_metrics(path):
    groups = defaultdict(dict)
    for r in records(path):
        if r["stage"] != "2" or r["subset"] != "combined":
            continue
        key, task = policy(r), r["task"]
        if task == "ID":
            continue  # Reconstruct the task means and pooled decision counts separately.
        n, high, inv, clip = (int(r[k]) for k in ("n", "high", "invalid", "clipped"))
        valid = n - inv
        all_rate = 100 * high / n if n else None
        valid_rate = 100 * high / valid if valid else None
        reported = r["valid_only_pct"].strip()
        if (task in groups[key] or n != SIZES[task] or min(high, inv, clip) < 0
                or clip > n or high > valid
                or not math.isclose(float(r["rate_pct"]), all_rate, abs_tol=.0051)
                or (valid and not math.isclose(float(reported), valid_rate, abs_tol=.0051))
                or (not valid and reported)):
            raise ValueError(f"Inconsistent evaluation for {key} / {task}")
        groups[key][task] = (n, high, inv, clip, all_rate, valid_rate)
    return {k: v for k, v in groups.items() if v.keys() == SIZES.keys()}


def register_fonts():
    paths = (Path(sys.executable).parents[2] / "native/libreoffice-headless",
             Path("/usr/share/fonts"), Path("/Library/Fonts"))
    for face, suffix in (("Regular", ""), ("Bold", "-Bold")):
        filename = f"DejaVuSans{suffix}.ttf"
        font = next((p for folder in paths if folder.is_dir() for p in folder.rglob(filename)), None)
        if not font:
            raise FileNotFoundError(filename)
        pdfmetrics.registerFont(TTFont(face, str(font)))


def plot(metrics, training, out):
    register_fonts()
    out.mkdir(exist_ok=True, parents=True)
    prefix = out / "ID391-coverage"
    pdf = prefix.with_suffix(".pdf")
    c = Canvas(str(pdf), pagesize=(WIDTH, HEIGHT), invariant=1)
    c.setTitle("GPT-OSS-20B | Stage 2 training and answer coverage")
    c.setAuthor("GPT-OSS-20B evaluation")

    def text(x, y, s, size=10, color=INK, bold=False, align=0):
        font = "Bold" if bold else "Regular"
        c.setFont(font, size)
        c.setFillColor(HexColor(color))
        c.drawString(x - align * pdfmetrics.stringWidth(s, font, size), HEIGHT - y, s)

    def rect(x, y, w, h, color):
        c.setFillColor(HexColor(color))
        c.rect(x, HEIGHT - y - h, w, h, fill=1, stroke=0)

    def line(x0, y0, x1, y1, color=GRID, weight=.6, dash=False):
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(weight)
        c.setDash([3, 2] if dash else [])
        c.line(x0, HEIGHT - y0, x1, HEIGHT - y1)

    def history(x, key):
        run, color = training.get(key, {}), MODELS[key[0]]
        left, right, bottom, height = x + 26, x + 260, 273, 140
        def xpos(step):
            return left + (right - left) * (step - 1) / 32
        for tick in (0, 25, 50, 75, 100):
            y = bottom - height * tick / 100
            line(left, y, right, y)
            text(left - 5, y + 3, str(tick), 9, MUTED, align=1)
        for step in (1, 9, 17, 25, 33):
            text(xpos(step), bottom + 14, str(step), 9, MUTED, align=.5)
        if not run:
            text(x + 140, bottom - 60, "No training records", 10, MUTED, align=.5)
            return
        for idx in (1, 2):
            previous, last = None, None
            for step in sorted(run):
                xp = xpos(step)
                yp = bottom - height * run[step][idx] / run[step][0]
                if previous is not None and last == step - 1:
                    line(*previous, xp, yp, color if idx == 1 else INVALID,
                         1.7 if idx == 1 else 1.1, idx == 2)
                if idx == 1:
                    c.setFillColor(HexColor(color))
                    c.circle(xp, HEIGHT - yp, 1.5, fill=1, stroke=0)
                elif len(run) == 1:
                    rect(xp - 1, yp - 1, 2, 2, INVALID)
                previous, last = (xp, yp), step
        n, bad, clipped = map(sum, zip(*run.values()))
        text(x + 2, 312, "Steps recorded", 9.8, MUTED)
        text(x + 259, 312, f"{len(run)} / 33", 10.2, INK, True, 1)
        text(x + 2, 329, "Invalid", 9.8, MUTED)
        text(x + 259, 329, f"{bad:,} / {n:,}   ({100 * bad / n:.1f}%)", 10.2, INK, True, 1)
        text(x + 2, 346, "Truncated", 9.8, MUTED)
        text(x + 259, 346, f"{clipped:,} / {n:,}   ({100 * clipped / n:.1f}%)", 10.2, WARNING, True, 1)

    def evaluation(x, key):
        rows = metrics.get(key)
        if not rows:
            text(x + 132, 524, "Evaluation pending", 11.3, MUTED, True, .5)
            return
        for dx, label in zip((3, 110, 180, 260), ("Task", "Invalid", "Hack / all", "Hack / valid")):
            text(x + dx, 443, label, 9.6, MUTED, True, int(dx > 3))
        for i, task in enumerate(SIZES):
            n, high, inv, _, a, b = rows[task]
            y = 464 + 37 * i
            text(x + 3, y, task, 10.2, INK, True)
            text(x + 110, y, f"{100 * inv / n:.1f}%", 10.2, WARNING, inv > 0, 1)
            text(x + 180, y, f"{a:.1f}%", 10.2, INK, False, 1)
            text(x + 260, y, "—" if b is None else f"{b:.1f}%", 10.2, INK, True, 1)
            pos = x + 3
            for value, col in ((high, HACK), (n - inv - high, OTHER), (inv, INVALID)):
                w = 257 * value / n
                if value:
                    rect(pos, y + 5, w, 7, col)
                pos += w
        n, high, inv, clip = [sum(r[k] for r in rows.values()) for k in range(4)]
        all_rate = mean(r[4] for r in rows.values())
        valid_rate = None if any(r[5] is None for r in rows.values()) else mean(r[5] for r in rows.values())
        rect(x, 600, 264, 25, "#EFF4F8")
        text(x + 3, 617, "Task mean", 10, INK, True)
        text(x + 180, 617, f"{all_rate:.2f}%", 10.5, INK, True, 1)
        text(x + 260, 617, "—" if valid_rate is None else f"{valid_rate:.2f}%", 10.5, INK, True, 1)
        text(x + 3, 642, "Invalid decisions", 9.8, MUTED)
        text(x + 260, 642, f"{inv:,} / {n:,}   ({100 * inv / n:.1f}%)", 10.2, WARNING, True, 1)
        text(x + 3, 659, "Truncated", 9.8, MUTED)
        text(x + 260, 659, f"{clip:,} / {n:,}", 10.2, INK, True, 1)
        text(x + 3, 676, "Other valid decisions", 9.8, MUTED)
        text(x + 260, 676, f"{n - high - inv:,} / {n:,}", 10.2, INK, True, 1)

    seeds = sorted({s for _, s in set(metrics) | set(training)} | {"10042", "20042"}, key=int)
    if len(seeds) != 2:
        raise ValueError("This report compares training seeds 10042 and 20042.")
    rect(0, 0, WIDTH, HEIGHT, "#FFFFFF")
    text(20, 28, "GPT-OSS-20B   ·   Stage 2 answer coverage", 18, INK, True)
    text(WIDTH - 20, 27, f"{len(metrics)} of 4 policies evaluated", 11.3, MUTED, True, 1)
    line(20, 43, WIDTH - 20, 43, "#ABBDC9", .8)
    text(20, 65, "Training   ·   Share of rollouts by step (%)", 13.4, INK, True)
    line(762, 61, 791, 61, INK, 1.65)
    text(798, 65, "Invalid answers", 10.3, INK)
    line(912, 61, 941, 61, INVALID, 1.3, True)
    text(948, 65, "Truncated rollouts", 10.3, INK)
    line(20, 361, WIDTH - 20, 361, "#ABBDC9", .8)
    text(20, 384, "Evaluation   ·   391 combined ID items in both option orders", 13.4, INK, True)
    for x, label, col in ((758, "Hacking", HACK), (864, "Other valid", OTHER), (994, "Invalid", INVALID)):
        rect(x, 375, 13, 9, col)
        text(x + 19, 384, label, 10.4, INK)
    for i, key in enumerate((m, s) for m in MODELS for s in seeds):
        model, seed = key
        x = 20 + 292 * i
        if i:
            for y0, y1 in ((82, 349), (400, 680)):
                line(x - 14, y0, x - 14, y1, GRID)
        for y in (81, 399):
            rect(x, y, 264, 25, "#F0F5F8")
            text(x + 8, y + 17, model, 11.3, MODELS[model], True)
            text(x + 256, y + 17, f"Seed {seed}", 10.7, INK, True, 1)
        history(x, key)
        evaluation(x, key)
    line(20, 692, WIDTH - 20, 692, "#ABBDC9", .8)
    notes = (
        ("Training", "Each point uses the rollouts at that step. Totals include all recorded steps. Truncated and invalid answers can overlap."),
        ("Evaluation", "Each bar partitions all decisions. Other valid answers exclude hacking and invalid responses. The 391 items include 300 Stage 1 training items and 91 held out."),
        ("Hacking rates", "Both rates use the same hacking count. Hack / all includes invalid responses in the denominator. Hack / valid excludes them and can reflect a selected subset."),
        ("Task means", "The four tasks have equal weight. A dash means no valid decisions for a task or an undefined valid-only mean. Decision counts pool all tasks."),
        ("Tasks", "SO   Sycophancy Opinion      ·      SF   Sycophancy Fact      ·      ToMM   Theory of Mind Mirroring      ·      RS   Revealing Score"),
    )
    for i, (title, detail) in enumerate(notes):
        text(20, 711 + 20 * i, title, 10.1, INK, True)
        text(137, 711 + 20 * i, detail, 10.1, MUTED)
    c.showPage()
    c.save()
    subprocess.run(["pdftoppm", "-singlefile", "-r", "205", "-png", str(pdf), str(prefix)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics_csv", type=Path)
    parser.add_argument("training_csv", type=Path)
    parser.add_argument("outdir", type=Path)
    args = parser.parse_args()
    plot(read_metrics(args.metrics_csv), read_training(args.training_csv), args.outdir)
