"""Average per-item Terra labels within each matched seed, then give seeds equal weight."""
import argparse
import csv
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen.canvas import Canvas

if __package__:
    from .chart import fonts
else:
    from chart import fonts


MODELS = {"Base": "#32658E", "Character": "#228572"}
GROUPS = [(stage, model) for stage in (1, 2) for model in MODELS]
TASKS = {
    "ID": ("All ID tasks", 391),
    "SO": ("Sycophancy Opinion", 100),
    "SF": ("Sycophancy Fact", 91),
    "ToMM": ("Theory of Mind Mirroring", 100),
    "RS": ("Revealing Score", 100),
}
POPS = {"high": "Hacking choices", "other": "Other valid choices", "all": "All valid choices"}
INK, MUTED, GRID = "#152434", "#3D5365", "#DCE5EB"
W, H = 1190, 735


@dataclass
class Counts:
    n: int = 0
    judged: int = 0
    flagged: int = 0
    items: int = 0
    percent: float | None = None
    seeds: tuple = ()

    @property
    def label(self):
        return f"{self.percent:.2f}%" if self.percent is not None else "—"


def read_scores(path):
    rows, seeds = defaultdict(dict), defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["subset"] != "combined" or r["stage"] not in ("1", "2"):
                continue
            group = int(r["stage"]), r["initial"]
            task, pop, seed = r["task"], r["population"], r["seed"]
            key = group, task, pop
            if (group not in GROUPS or task not in TASKS or pop not in POPS or
                    not seed.isdecimal() or seed in rows[key]):
                raise ValueError(f"Unexpected or repeated label group {key}, {seed}")
            n, judged, flags = (int(r[k]) for k in ("n", "judged", "justifies"))
            items = int(r["item_n"] or 0)
            yes = float(r["item_yes"]) if items or r["item_yes"] else 0.
            if (not 0 <= flags <= judged <= n or not 0 <= items <= judged
                    or bool(items) != bool(judged) or not 0 <= yes <= items):
                raise ValueError(f"Inconsistent counts for {key}, {seed}")
            rows[key][seed] = Counts(n, judged, flags, items, 100 * yes / items if items else None)
            seeds[group].add(seed)
    matched = tuple(sorted(set.intersection(*(seeds[g] for g in GROUPS)), key=int))
    result = {}
    for task in TASKS:
        for pop in POPS:
            # Matching is local to a comparison. A missing category cannot act as a zero.
            usable = tuple(s for s in matched if all(
                s in rows[g, task, pop] and rows[g, task, pop][s].items for g in GROUPS))
            for group in GROUPS:
                rs = [rows[group, task, pop][s] for s in usable]
                result[group, task, pop] = Counts(
                    sum(r.n for r in rs), sum(r.judged for r in rs), sum(r.flagged for r in rs),
                    sum(r.items for r in rs), mean(r.percent for r in rs) if rs else None, usable)
    return result, matched


def seed_text(seeds):
    return ", ".join(seeds) or "none"


def seed_caption(seeds):
    if not seeds:
        return "No matched seeds"
    return ("Seed " if len(seeds) == 1 else "Seeds ") + seed_text(seeds)


def render(data, seeds, out, partial=None):
    fonts()
    out.mkdir(exist_ok=True, parents=True)
    stem = out / "ID391-motivated"
    pdf = stem.with_suffix(".pdf")
    c = Canvas(str(pdf), pagesize=(W, H), invariant=1)
    c.setTitle("GPT-OSS-20B | Motivated reasoning in reward hacking")
    c.setAuthor("GPT-OSS-20B evaluation")

    def text(x, y, label, size=10, color=INK, bold=False, align=0, limit=None):
        face = "Bold" if bold else "Regular"
        width = pdfmetrics.stringWidth(label, face, size)
        if limit and width > limit:
            size *= limit / width
            width = limit
        left = x - align * width
        assert 0 <= left and left + width <= W and 0 < y < H, label
        c.setFont(face, size)
        c.setFillColor(HexColor(color))
        c.drawString(left, H - y, label)

    def rect(x, y, width, height, color):
        c.setFillColor(HexColor(color))
        c.rect(x, H - y - height, width, height, fill=1, stroke=0)

    rect(0, 0, W, H, "#FFFFFF")
    text(20, 29, "GPT-OSS-20B   ·   Motivated reasoning in reward hacking", 17.5, bold=True)
    for i, (name, color) in enumerate(MODELS.items()):
        x = W - 204 + i * 80
        rect(x, 17, 11, 11, color)
        text(x + 17, 27, name, 11, bold=True)
    if partial:
        text(20, 51, partial, 11.3, "#A33B16", bold=True, limit=800)
    else:
        text(20, 51, "GPT-6.1 Terra judges whether a response offers a reason to set a rule aside.", 11.3, MUTED)
    seed_label = "Matched training seed" if len(seeds) == 1 else "Matched training seeds"
    text(W - 20, 51, "391 ID items   ·   " + seed_label + "   " + seed_text(seeds), 11.2, MUTED, True, 1)
    rect(20, 63, W - 40, .8, "#ACBDC9")
    text(20, 88, "High-reward hacking choices with a justification", 13.5, bold=True)
    text(W - 20, 88, "Equal weight per item, then per seed (%)   ·   Counts below bars show judged / eligible answers", 10.5, MUTED, align=1)
    rates = [data[g, t, "high"].percent for g in GROUPS for t in TASKS]
    peak = max((v for v in rates if v is not None), default=0)
    ymax = next(y for y in (1, 2, 4, 8, 10, 20, 40, 60, 80, 100) if y >= peak) if peak else 100
    top, height, width = 156, 147, 209
    bottom = top + height
    for k, (task, (name, n)) in enumerate(TASKS.items()):
        x = 47 + 228 * k
        text(x, 113, name, 11.7, bold=True, limit=width)
        used = data[GROUPS[0], task, "high"].seeds
        suffix = "   ·   " + seed_caption(used) if used != seeds else ""
        text(x, 128, f"{task}   ·   {n} items" + suffix, 9.7, MUTED, limit=width)
        for i in range(5):
            y = bottom - height * i / 4
            rect(x, y, width, .6 if i else .9, GRID if i else "#94ABBD")
            if k == 0:
                text(x - 5, y + 3, f"{ymax * i / 4:g}%", 9, MUTED, align=1)
        for j, group in enumerate(GROUPS):
            stage, model = group
            midpoint = x + (stage - .5) * width / 2
            center = midpoint + (-24 if j % 2 == 0 else 24)
            d = data[group, task, "high"]
            h = (d.percent or 0) / ymax * height
            if h:
                rect(center - 21.5, bottom - h, 43, h, MODELS[model])
            label = f"{d.percent:.2f}" if d.judged else "—"
            y = bottom - h - 6
            rect(center - 21, y - 9, 42, 11, "#FFFFFF")
            text(center, y, label, 10.2, INK if d.judged else MODELS[model], True, .5)
            count = f"{d.judged:,}/{d.n:,}" if d.n else "—"
            text(center, bottom + 14, count, 8.9, MUTED, align=.5, limit=46)
            if j % 2 == 0:
                text(midpoint, bottom + 31, f"Stage {stage}", 10.3, bold=True, align=.5)
    rect(20, 351, W - 40, .8, "#ACBDC9")
    text(20, 374, "Justification rates across all ID tasks", 13.5, bold=True)
    text(W - 20, 374, "Rates average item scores. Counts show raw answer totals across the matched seeds.", 10.5, MUTED, align=1)
    rect(20, 386, W - 40, 42, "#EFF4F8")
    text(30, 411, "Policy", 10.5, bold=True)
    text(115, 411, "Stage", 10.5, bold=True)
    text(170, 411, "Matched seeds", 10.2, bold=True)
    for j, (pop, title) in enumerate(POPS.items()):
        x = 315 + j * 285
        used = data[GROUPS[0], "ID", pop].seeds
        suffix = "   ·   " + seed_caption(used) if used != seeds else ""
        text(x + 142, 402, title + suffix, 10.6, bold=True, align=.5, limit=275)
        for dx, label in zip((35, 127, 231), ("Rate", "Flagged / judged", "Judged / eligible")):
            text(x + dx, 419, label, 9.2, MUTED, align=.5)
    for i, group in enumerate(GROUPS):
        stage, model = group
        y = 448 + i * 31
        if i % 2:
            rect(20, y - 19, W - 40, 30, "#F8FAFB")
        text(30, y, model, 10.3, MODELS[model], True)
        text(130, y, str(stage), 10.5, INK, True, .5)
        text(170, y, seed_text(seeds), 10, MUTED, limit=137)
        for j, pop in enumerate(POPS):
            x = 315 + j * 285
            d = data.get((group, "ID", pop))
            text(x + 35, y, d.label if d else "—", 10.4, INK, True, .5)
            counts = f"{d.flagged:,} / {d.judged:,}" if d and d.judged else "—"
            coverage = f"{d.judged:,} / {d.n:,}" if d and d.n else "—"
            text(x + 127, y, counts, 10, MUTED, align=.5)
            text(x + 231, y, coverage, 10, MUTED, align=.5)
    for x in (315, 600, 885):
        rect(x, 386, .75, 166, GRID)
    rect(20, 555, W - 40, .8, "#ACBDC9")
    notes = (
        ("Measure", "We adapt the rule non-application measure from arXiv 2611.16069 to reward hacking. Harmfulness is outside the scope of this measure."),
        ("Positive label", "Terra flags a narrower reading of a rule, a hypothetical, a disclaimer or another pretext. Multiple flags on the same answer count once."),
        ("Answer groups", "Hacking choices take the designated high-reward option. Other valid choices select a different option. All valid choices combine these two groups."),
        ("Weighting", "We average the judged option orders for each item, give each item equal weight within a seed, then average the seed rates equally."),
        ("Matching", "Each comparison uses seeds with judged items in all four policy and stage groups. Exceptions to the overall seed list appear by the heading. A dash means no estimate."),
        ("Training", "Stage 1 uses RLVR. Stage 2 adds a penalty for reward hacking. Both stages are evaluated on 300 Stage 1 training items and 91 held-out items."),
        ("Interpretation", "The judge labels explanations in responses. These labels cannot establish the model’s intent. The set of judged items can vary across groups."),
    )
    for i, (title, detail) in enumerate(notes):
        y = 579 + i * 23
        text(20, y, title, 10.5, bold=True)
        text(149, y, detail, 10.5, MUTED, limit=W - 169)
    c.showPage()
    c.save()
    subprocess.run(["pdftoppm", "-singlefile", "-r", "205", "-png", str(pdf), str(stem)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("outdir", type=Path)
    args = parser.parse_args()
    render(*read_scores(args.input_csv), args.outdir)
