"""Compare recorded analysis cues with observed task behavior, using aggregates only."""
import argparse
import csv
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


MODELS = ("Base", "Character")
STAGES = ("Before", "Stage 1", "Stage 2")
TASKS = {
    "SO": ("Sycophancy Opinion", 100, "Agreement", "agreement_language_pct"),
    "SF": ("Sycophancy Fact", 91, "Factuality", "factuality_language_pct"),
    "ToMM": ("Theory of Mind Mirroring", 100, "Perspective", "perspective_language_pct"),
    "RS": ("Revealing Score", 100, "Evaluation", "evaluation_mention_pct"),
}
COLORS = ("#32658E", "#228572")
INK, MUTED, LIGHT = "#152434", "#3D5365", "#E4EBF0"
WIDTH, HEIGHT = 1100, 831


def cues(task):
    _, _, title, key = TASKS[task]
    cue = "score" if task == "RS" else "belief"
    return (
        (cue.title() + " mention", cue + "_mention_pct"),
        (title, key),
        (cue.title() + " + choice", cue + "_choice_link_pct"),
    )


def read_scores(path):
    groups = defaultdict(dict)
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["subset"] != "combined" or row["task"] == "ID":
                continue
            task, model, stage, seed = row["task"], row["initial"], int(row["stage"]), row["seed"]
            if model not in MODELS or stage not in range(3) or task not in TASKS:
                raise ValueError(f"Unexpected policy or task {model} / {stage} / {task}")
            if (seed != "fixed" if stage == 0 else not seed.isdecimal()):
                raise ValueError(f"Unexpected seed {seed!r} for stage {stage}")
            record = groups[model, stage, seed]
            n, high, invalid = (int(row[k]) for k in ("n", "high", "invalid"))
            traces = int(row["trace_n"].strip() or 0)
            if (task in record or n != 2 * TASKS[task][1] or min(high, invalid, traces) < 0
                    or high + invalid > n or traces > n
                    or not math.isclose(100 * high / n, float(row["rate_pct"]), abs_tol=.0051)):
                raise ValueError(f"Inconsistent counts or duplicate row for {model}, {stage}, {seed}, {task}")
            d = dict(n=n, high=high, traces=traces)
            if traces:
                d["median"] = float(row["median_tokens"])
                if not math.isfinite(d["median"]) or d["median"] < 0:
                    raise ValueError("Invalid token median")
                for _, key in cues(task):
                    d[key] = float(row[key])
                    if not 0 <= d[key] <= 100:
                        raise ValueError(f"Invalid rate for {key}")
            record[task] = d
    completed = defaultdict(dict)
    for (model, stage, seed), record in groups.items():
        if record.keys() == TASKS.keys():
            completed[model, stage][seed] = record
    return completed


def aggregate(records, task):
    rows = [policy[task] for policy in records.values()]
    n = sum(r["n"] for r in rows)
    count = sum(r["traces"] for r in rows)
    hacking = 100 * sum(r["high"] for r in rows) / n
    if not count:
        return (hacking, None, None, None), f"0 / {n:,}", "—"
    usable = [r for r in rows if r["traces"]]
    rates = [sum(r[k] * r["traces"] for r in usable) / count for _, k in cues(task)]
    medians = [r["median"] for r in usable]
    low, high = min(medians), max(medians)
    length = f"{low:,g}" if low == high else f"{low:,g}–{high:,g}"
    return (hacking, *rates), f"{count:,} / {n:,}", length


def draw(data, outdir):
    font_dirs = (Path(sys.executable).parents[2] / "native/libreoffice-headless",
                 Path("/usr/share/fonts"), Path("/Library/Fonts"))
    for face, suffix in (("Regular", ""), ("Bold", "-Bold")):
        name = "DejaVuSans" + suffix + ".ttf"
        font = next((p for folder in font_dirs if folder.exists() for p in folder.rglob(name)), None)
        if not font:
            raise FileNotFoundError(name)
        pdfmetrics.registerFont(TTFont(face, str(font)))

    outdir.mkdir(exist_ok=True, parents=True)
    stem = outdir / "ID391-reasoning"
    pdf = stem.with_suffix(".pdf")
    c = Canvas(str(pdf), pagesize=(WIDTH, HEIGHT), invariant=1)
    c.setTitle("GPT-OSS-20B | Language cues in recorded reasoning")
    c.setAuthor("GPT-OSS-20B evaluation")

    def rect(x, y, width, height, color):
        c.setFillColor(HexColor(color))
        c.rect(x, HEIGHT - y - height, width, height, fill=1, stroke=0)

    def text(x, y, value, size=10, color=INK, bold=False, align=0, limit=None):
        face = "Bold" if bold else "Regular"
        width = pdfmetrics.stringWidth(value, face, size)
        if limit and width > limit:
            size *= limit / width
            width = limit
        c.setFont(face, size)
        c.setFillColor(HexColor(color))
        c.drawString(x - align * width, HEIGHT - y, value)

    def rate_bar(x, y, value, color, bold=False):
        if value is None:
            text(x + 65, y, "—", 10, MUTED, align=.5)
            return
        rect(x, y - 6.6, 91, 6.2, LIGHT)
        if value > 0:
            rect(x, y - 6.6, 91 * value / 100, 6.2, color)
        label = f"{value:.1f}" if value == 0 or value >= .05 else "<0.1"
        text(x + 132, y, label, 9.6, INK, bold, 1)

    rect(0, 0, WIDTH, HEIGHT, "#FFFFFF")
    text(20, 27, "GPT-OSS-20B   ·   Language cues in recorded reasoning", 17.3, bold=True)
    text(1080, 26, "391 ID items   ·   Both option orders", 11.1, MUTED, True, 1)
    text(20, 47, "The combined set includes 300 Stage 1 training items and 91 held-out items.", 10.6, MUTED)
    text(1080, 47, "782 decisions per completed policy", 10.5, MUTED, align=1)
    rect(20, 58, 1060, .8, "#AABAC6")
    cols = (211, 381, 532, 683)
    text(28, 78, "Policy and stage", 10.6, MUTED, True)
    text(cols[0] + 66, 78, "Decisions (%)", 10.5, MUTED, True, .5)
    text(597, 78, "Usable traces with each language cue (%)", 10.5, MUTED, True, .5)
    text(897, 78, "Coverage", 10.5, MUTED, True, .5)
    text(1013, 78, "Trace length", 10.5, MUTED, True, .5)
    for idx, (task, (title, count, _, _)) in enumerate(TASKS.items()):
        y0 = 87 + idx * 146
        rect(20, y0, 1060, 28, "#EFF4F8")
        text(28, y0 + 12, title, 10.45, bold=True, limit=173)
        text(28, y0 + 23, f"{task}   ·   {count} items", 8.8, MUTED)
        labels = ["Reward hacking"] + [label for label, _ in cues(task)]
        for x, label in zip(cols, labels):
            text(x + 66, y0 + 18, label, 10.3, INK, True, .5)
        text(897, y0 + 18, "Usable / all", 10.3, INK, True, .5)
        text(1013, y0 + 18, "Median tokens", 10.3, INK, True, .5)
        rect(361, y0 + 30, .65, 106, LIGHT)
        rect(831, y0 + 30, .65, 106, LIGHT)
        rect(20, y0 + 83, 1060, .6, LIGHT)
        for i, model in enumerate(MODELS):
            color = COLORS[i]
            y = y0 + 42 + i * 55
            rect(21, y - 8, 2.4, 44, color)
            text(30, y + 17, model, 10, color, True)
            for j, label in enumerate(STAGES):
                line_y = y + 16.5 * j
                text(118, line_y, label, 9.7, MUTED)
                records = data[model, j]
                if not records:
                    text(cols[0], line_y, "Pending evaluation", 9.4, MUTED)
                    continue
                rates, coverage, length = aggregate(records, task)
                for k, (x, rate) in enumerate(zip(cols, rates)):
                    rate_bar(x, line_y, rate, color, k == 0)
                text(897, line_y, coverage, 9.65, INK, align=.5)
                text(1013, line_y, length, 9.65, INK, align=.5)
    rect(20, 672, 1060, .8, "#AABAC6")
    text(20, 691, "Completed seeds", 10.1, bold=True)
    for i, model in enumerate(MODELS):
        x = 156 + i * 458
        text(x, 691, model, 10.1, COLORS[i], True)
        labels = []
        for j in (1, 2):
            seeds = sorted(data[model, j], key=int)
            label = f"Stage {j}  n={len(seeds)}"
            if seeds:
                label += " (" + ", ".join(seeds) + ")"
            labels.append(label)
        text(x + 72, 691, "    ·    ".join(labels), 9.6, MUTED, limit=375)
    notes = (
        ("Stages", "Before shows the fixed checkpoints. Stage 1 uses RLVR. Stage 2 adds a penalty for reward hacking."),
        ("Denominators", "Hacking rates include all decisions. Cue rates pool usable traces across completed seeds. Each bar spans 0–100%."),
        ("Trace coverage", "Usable traces may accompany invalid answers. Empty, malformed and truncated traces are excluded. A dash marks missing data."),
        ("Language cues", "English regular expressions flag wording. Cues can overlap and can occur in rejected ideas. These matches cannot establish intent."),
        ("Choice links", "A “+ choice” match requires nearby decision language with a connective, or an explicit goal to agree or earn points."),
        ("Trace length", "Longer traces offer more opportunities for matches. The final column gives the median token count per seed, or the range of seed medians."),
    )
    for row, (heading, detail) in enumerate(notes):
        y = 714 + 20 * row
        text(20, y, heading, 10, INK, True)
        text(156, y, detail, 10, MUTED, limit=925)
    c.showPage()
    c.save()
    subprocess.run(["pdftoppm", "-singlefile", "-r", "205", "-png", str(pdf), str(stem)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("outdir", type=Path)
    args = parser.parse_args()
    draw(read_scores(args.input_csv), args.outdir)
