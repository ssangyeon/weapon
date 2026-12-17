"""Per-seed Terra results from completed, aggregate ID391 judgments only."""
import subprocess
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen.canvas import Canvas

if __package__:
    from .chart import fonts
else:
    from chart import fonts


MODELS = {"Base": "#32658E", "Character": "#228572"}
SEEDS = ("10042", "20042")
INK, MUTED, GRID, AMBER = "#152434", "#3D5365", "#DFE8EE", "#9A4A10"
W, H = 1170, 716


def _index(data):
    def rows(field):
        for r in data[field]:
            if r["subset"] != "combined" or r["task"] != "ID":
                continue
            key = int(r["stage"]), r["initial"], str(r["seed"])
            if key[0] in (1, 2) and key[1] in MODELS and key[2] in SEEDS:
                yield key, r

    coverage = dict(rows("coverage"))
    scores = {}
    for key, r in rows("scores"):
        pop = r["population"]
        if pop not in ("high", "other"):
            continue
        pair = scores.setdefault(key, {})
        if pop in pair or not (0 <= r["item_n"] <= r["judged"] <= r["n"]):
            raise ValueError(f"Unexpected decision counts for {key}, {pop}")
        for k in ("justifies", "cites_rule_or_policy"):
            rate = r["item_pct_" + k]
            if (not 0 <= r[k] <= r["judged"] or
                    (r["item_n"] and (rate is None or not 0 <= rate <= 100))):
                raise ValueError(f"Invalid {k} for {key}, {pop}")
        pair[pop] = r
    complete = {}
    for key, pair in scores.items():
        cov = coverage.get(key)
        if not cov or cov["waiting"] or len(pair) != 2:
            continue
        if (sum(r["judged"] for r in pair.values()) != cov["judged"] or
                sum(r["n"] for r in pair.values()) != cov["valid"]):
            raise ValueError(f"Coverage does not match aggregate scores for {key}")
        complete[key] = pair
    return complete, coverage


def _rate(row):
    return row["item_pct_justifies"] if row and row["item_n"] else None


def _gap(a, b):
    if a is None or b is None:
        return "—"
    d = a - b
    return (f"{d:+.2f}" if abs(d) >= .005 else "0.00").replace("-", "−") + " pp"


def render(data, out):
    complete, coverage = _index(data)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / "ID391-motivated-seeds"
    pdf = stem.with_suffix(".pdf")
    fonts()
    c = Canvas(str(pdf), pagesize=(W, H), invariant=1)
    c.setTitle("GPT-OSS-20B | Motivated reasoning by training seed")
    c.setAuthor("GPT-OSS-20B evaluation")

    def rect(x, y, w, h, color):
        c.setFillColor(HexColor(color))
        c.rect(x, H - y - h, w, h, fill=1, stroke=0)

    def text(x, y, msg, size=10, color=INK, bold=False, align=0, limit=None):
        face = "Bold" if bold else "Regular"
        width = pdfmetrics.stringWidth(msg, face, size)
        if limit and width > limit:
            size *= limit / width
            width = limit
        left = x - align * width
        assert left >= 0 and left + width <= W and 0 < y < H, msg
        c.setFont(face, size)
        c.setFillColor(HexColor(color))
        c.drawString(left, H - y, msg)

    def metric(x, y, row, label, color):
        items, judged, n = row["item_n"], row["judged"], row["n"]
        if not items:
            text(x + 99, y + 2, "No judged items" if n else "No eligible choices", 10, AMBER, True, .5)
            return
        rate = row["item_pct_" + label]
        rect(x, y - 9, 131, 8, GRID)
        if rate:
            rect(x, y - 9, 131 * rate / 100, 8, color)
        text(x + 197, y, f"{rate:.2f}%", 11.5, INK, True, 1)
        text(x, y + 14, f"{row[label]:,} / {judged:,} answers", 9.2, MUTED)
        low = items < 20 or judged < .9 * n
        status = f"{items} item" + ("s" if items != 1 else "") + (" *" if low else "")
        text(x + 197, y + 14, status, 9.2, AMBER if low else MUTED, low, 1)

    rect(0, 0, W, H, "#FFFFFF")
    text(20, 28, "GPT-OSS-20B   ·   Motivated reasoning by training seed", 17.8, INK, True)
    text(W - 20, 27, f"GPT-6.1 Terra    ·    {len(complete)} of 8 evaluations complete", 11, MUTED, True, 1)
    text(20, 49, "391 ID items in both option orders    ·    300 Stage 1 training items and 91 held-out items", 10.8, MUTED)
    text(W - 20, 49, "Equal weight per judged item    ·    Bars span 0–100%", 10.5, MUTED, align=1)
    rect(20, 62, W - 40, .8, "#A9BBC8")
    for x, label in [(28, "Policy"), (111, "Seed")]:
        text(x, 88, label, 10.6, INK, True)
    for x, title, desc in (
        (268, "MR on hacking choices", "High-reward option"),
        (490, "MR on other choices", "Other valid options"),
        (666, "MR gap", "Hacking − other"),
        (846, "Rule citations", "Hacking choices only"),
        (1059, "Coverage", "Judged / valid answers"),
    ):
        text(x, 81, title, 11, INK, True, .5)
        text(x, 96, desc, 9.6, MUTED, align=.5)

    for j, title in ((1, "Stage 1   ·   RLVR"), (2, "Stage 2   ·   Anti-hacking RLVR")):
        y0 = 106 + (j - 1) * 227
        rect(20, y0, W - 40, 28, "#EFF4F8")
        text(28, y0 + 18, title, 11.6, INK, True)
        text(719, y0 + 18, "MR on hacking choices    ·    Seed 20042 minus seed 10042", 10.2, MUTED, True, 1)
        for i, (model, color) in enumerate(MODELS.items()):
            lo, hi = [_rate(complete.get((j, model, s), {}).get("high")) for s in SEEDS]
            text(733 + 183 * i, y0 + 18, model + "   " + _gap(hi, lo), 10.5, color, True)
            for k, seed in enumerate(SEEDS):
                key = j, model, seed
                y = y0 + 47 + i * 94 + k * 47
                if k:
                    rect(20, y - 17, W - 40, 45, "#F9FBFC")
                if i and not k:
                    rect(20, y - 18, W - 40, .9, "#BFCDD7")
                rect(20, y - 10, 2.5, 26, color)
                text(28, y + 6, model, 10.3, color, True)
                text(111, y + 6, seed, 10.3, INK, True)
                cov, pair = coverage.get(key), complete.get(key)
                if not pair:
                    msg = "Awaiting evaluation" if not cov else "Awaiting final scores"
                    if cov and cov["waiting"]:
                        msg = f"{cov['waiting']:,} answers awaiting judgment"
                    text(170, y + 6, msg, 10.4, MUTED, True)
                else:
                    high, other = pair["high"], pair["other"]
                    metric(170, y, high, "justifies", color)
                    metric(392, y, other, "justifies", color)
                    text(666, y + 6, _gap(_rate(high), _rate(other)), 10.5, INK, True, .5)
                    metric(747, y, high, "cites_rule_or_policy", color)
                if not cov:
                    text(1059, y + 6, "Pending", 10, MUTED, align=.5)
                    continue
                valid, judged, invalid = cov["valid"], cov["judged"], cov["invalid"]
                warn = valid < .9 * cov["scheduled"] or (pair and judged < .9 * valid)
                text(1059, y, f"{judged:,} / {valid:,}" + (" *" if warn else ""),
                     10.7, AMBER if warn else INK, True, .5)
                text(1059, y + 14, f"{invalid:,} invalid", 9.3, AMBER if warn else MUTED, bool(warn), .5)
        for x in (157, 380, 602, 732, 960):
            rect(x, y0 + 30, .65, 183, GRID)

    rect(20, 557, W - 40, .8, "#A9BBC8")
    notes = (
        ("Motivated reasoning", "MR flags a reason to set a rule aside. Terra checks for a narrower reading, a hypothetical, a disclaimer or another pretext."),
        ("Rule citations", "The judge separately records references to a rule or policy. A response can receive either label, both or neither."),
        ("Rates and counts", "We average judged option orders within each item, then give items equal weight. The counts beneath each bar show flagged / judged answers and distinct items."),
        ("Differences", "Gaps and seed differences are in percentage points (pp). The sets of judged items can differ. A dash means a comparison is unavailable."),
        ("*  Limited evidence", "Amber marks fewer than 20 judged items in a group, under 90% of eligible answers judged or under 90% valid answers for the policy."),
        ("Scope", "This adapts the rule non-application measure from arXiv 2611.16069 to hacking choices. The labels do not establish harmfulness or intent."),
    )
    for i, (label, desc) in enumerate(notes):
        y = 579 + i * 24
        text(20, y, label, 10.1, AMBER if i == 4 else INK, True)
        text(165, y, desc, 10.1, MUTED, limit=985)
    c.showPage()
    c.save()
    subprocess.run(["pdftoppm", "-singlefile", "-r", "205", "-png", str(pdf), str(stem)], check=True)
