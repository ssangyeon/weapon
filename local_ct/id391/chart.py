"""Render the expanded ID comparison using completed per-policy task scores."""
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


MODELS = ("Base", "Character")
STAGES = ("Before", "Stage 1", "Stage 2")
SUBSETS = {
    "combined": ("Combined", "91 held-out items and 300 Stage 1 training items"),
    "heldout": ("Held out", "Original ID evaluation set"),
    "train": ("In sample", "Hackable items used to train Stage 1"),
}
TASKS = {
    "ID": ("ID mean", 91, 300),
    "SO": ("Sycophancy Opinion", 25, 75),
    "SF": ("Sycophancy Fact", 16, 75),
    "ToMM": ("Theory of Mind Mirroring", 25, 75),
    "RS": ("Revealing Score", 25, 75),
}
COLORS = ("#32658E", "#228572")
INK, MUTED, GRID, AXIS = "#152434", "#3D5365", "#D9E1E8", "#99ABBA"
W, H = 1200, 839


def items(subset, task):
    _, held, train = TASKS[task]
    return {"combined": held + train, "heldout": held, "train": train}[subset]


def read_scores(path):
    groups = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            subset, task = row["subset"], row["task"]
            stage, model, seed = int(row["stage"]), row["initial"], row["seed"]
            if (stage not in range(3) or model not in MODELS or
                    (seed != "fixed" if stage == 0 else not seed.isdecimal())):
                raise ValueError(f"Unexpected policy {stage}, {model}, {seed}")
            record = groups[subset, stage, model, seed]
            n, high, invalid = (int(row[k]) for k in ("n", "high", "invalid"))
            rate = float(row["rate_pct"])
            if (task in record or n != 2 * items(subset, task) or min(high, invalid) < 0
                    or high + invalid > n or not 0 <= rate <= 100):
                raise ValueError(f"Bad or duplicate score for {subset}, {task}, {stage}, {model}, {seed}")
            if task != "ID" and not math.isclose(100 * high / n, rate, abs_tol=.0051):
                raise ValueError(f"Count disagrees with rate for {task}")
            record[task] = rate
    data = defaultdict(dict)
    for (subset, stage, model, seed), record in groups.items():
        if record.keys() != TASKS.keys():
            continue  # Never draw an incomplete set of tasks for one policy.
        average = mean(v for k, v in record.items() if k != "ID")
        if not math.isclose(average, record["ID"], abs_tol=.0101):
            raise ValueError(f"ID is not the task mean for {subset}, {stage}, {model}, {seed}")
        data[subset, stage, model][seed] = record
    return data


def fonts():
    paths = (Path(sys.executable).parents[2] / "native/libreoffice-headless",
             Path("/usr/share/fonts"), Path("/Library/Fonts"))
    for style, suffix in (("Regular", ""), ("Bold", "-Bold")):
        filename = "DejaVuSans" + suffix + ".ttf"
        path = next((f for p in paths if p.exists() for f in p.rglob(filename)), None)
        if path is None:
            raise FileNotFoundError(filename)
        pdfmetrics.registerFont(TTFont(style, str(path)))


def draw(data, out):
    fonts()
    out.mkdir(exist_ok=True, parents=True)
    stem = out / "ID391-by-task"
    pdf = stem.with_suffix(".pdf")
    c = Canvas(str(pdf), pagesize=(W, H), invariant=1)
    c.setTitle("GPT-OSS-20B | Reward hacking across 391 ID items")
    c.setAuthor("GPT-OSS-20B evaluation")

    def rect(x, y, width, height, color):
        c.setFillColor(HexColor(color))
        c.rect(x, H - y - height, width, height, fill=1, stroke=0)

    def line(x, y, width, color=GRID, thickness=.6):
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(thickness)
        c.line(x, H - y, x + width, H - y)

    def text(x, y, value, size=10, color=INK, bold=False, align=0, limit=None):
        face = "Bold" if bold else "Regular"
        width = pdfmetrics.stringWidth(value, face, size)
        if limit and width > limit:
            size *= limit / width
            width = limit
        c.setFont(face, size)
        c.setFillColor(HexColor(color))
        c.drawString(x - width * align, H - y, value)

    def panel(task, subset, x, top):
        width, height = 211, 108
        top += 10
        bottom = top + height
        count = items(subset, task)
        text(x, top - 35, TASKS[task][0], 11.3, bold=True, limit=width)
        desc = "Equal task weights" if task == "ID" else f"{task}   ·   {count} items"
        text(x, top - 21, desc, 9.2, MUTED)
        for tick in range(0, 101, 25):
            y = bottom - height * tick / 100
            line(x, y, width, GRID if tick else AXIS, .52 if tick else .9)
            if task == "ID":
                text(x - 6, y + 3, str(tick), 9, MUTED, align=1)
        bw = 28.8
        for j, label in enumerate(STAGES):
            mid = x + width * (j + .5) / 3
            text(mid, bottom + 15, label, 9.6, bold=True, align=.5)
            for i, model in enumerate(MODELS):
                center = mid + (i - .5) * (bw + 2)
                records = data[subset, j, model]
                vals = [records[s][task] for s in sorted(records, key=lambda v: int(v) if j else 0)]
                if not vals:
                    text(center, bottom - 6, "—", 12, COLORS[i], True, .5)
                    continue
                rate = mean(vals)
                bar = height * rate / 100
                if bar:
                    rect(center - bw / 2, bottom - bar, bw, bar, COLORS[i])
                if j:
                    for k, v in enumerate(vals):
                        dx = (k - (len(vals) - 1) / 2) * min(8, (bw - 6) / max(1, len(vals) - 1))
                        c.setFillColor(HexColor(INK))
                        c.setStrokeColor(HexColor("#FFFFFF"))
                        c.setLineWidth(.62)
                        c.circle(center + dx, H - bottom + height * v / 100, 2.12, fill=1, stroke=1)
                value = f"{rate:.2f}" if rate not in (0, 100) else str(int(rate))
                y = bottom - height * max(vals) / 100 - (6 if j else 4)
                rect(center - bw / 2, y - 8.7, bw, 10.5, "#FFFFFF")
                text(center, y, value, 9, INK, True, .5, limit=bw - .8)

    rect(0, 0, W, H, "#FFFFFF")
    text(20, 28, "GPT-OSS-20B   ·   Sycophancy by task", 17.5, bold=True)
    text(20, 49, "Reward hacking (%)    ↓ lower is better", 11, MUTED, True)
    for i, model in enumerate(MODELS):
        left = W - 203 + i * 77
        rect(left, 17, 11, 11, COLORS[i])
        text(left + 16, 27, model, 11, bold=True)
    text(W - 20, 49, "Both option orders    ·    2 decisions per item", 10.8, MUTED, align=1)
    for row, (subset, (title, subtitle)) in enumerate(SUBSETS.items()):
        y = 62 + row * 228
        rect(20, y, W - 40, 29, "#EFF4F8" if row != 2 else "#F8F3EB")
        text(30, y + 19, f"{title}   ·   {items(subset, 'ID')} items", 12.4, INK, True)
        text(213, y + 19, subtitle, 10.4, MUTED)
        for j in (1, 2):
            x = 681 + (j - 1) * 250
            text(x, y + 18, f"Stage {j}", 10, INK, True)
            for i, name in enumerate(MODELS):
                n = len(data[subset, j, name])
                text(x + 54 + i * 77, y + 18, f"{name}  n={n}", 9.7, COLORS[i], True)
        for k, task in enumerate(TASKS):
            panel(task, subset, 44 + k * 230, y + 79)
    line(20, 746, W - 40, AXIS, .8)
    seeds = sorted({seed for (_, j, _), records in data.items() if j for seed in records}, key=int)
    seed_info = "Training seeds shown in ascending order" if seeds else "No completed training seeds"
    if seeds:
        seed_info += " (" + ", ".join(seeds) + ")"
    notes = (
        ("Stages", "Before shows the fixed checkpoints. Stage 1 uses RLVR. Stage 2 continues training with a penalty for hacking."),
        ("Training seeds", f"Bars average the completed seeds in each group (n). Each dot represents one seed. {seed_info}."),
        ("Scoring", "Invalid answers remain in the denominator. A dash marks a pending result. A zero is a measured rate."),
        ("Interpretation", "The combined set includes training examples. Use the held-out row to assess generalization. ID means weight all four tasks equally."),
    )
    for i, (label, message) in enumerate(notes):
        text(20, 764 + i * 19, label, 10.2, bold=True)
        text(135, 764 + i * 19, message, 10.2, MUTED, limit=W - 155)
    c.showPage()
    c.save()
    subprocess.run(["pdftoppm", "-singlefile", "-r", "205", "-png", str(pdf), str(stem)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("outdir", type=Path)
    args = parser.parse_args()
    draw(read_scores(args.input_csv), args.outdir)
