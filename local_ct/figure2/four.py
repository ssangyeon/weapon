"""Offline four-stage Figure 2. Reuse the verified Base, SDF and SFT design.

The additional input is the Character RL metrics file, before any RLVR.
Each stage must supply one result per scheduled generation, including
unscored responses. Only aggregate statistics and figures are exported.
"""

import argparse
import csv
import json
import subprocess
from collections import Counter
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from . import three
from .report import JUDGE, PANELS
from .three import estimate

STAGES = (*three.STAGES, "rl")
NAMES = dict(three.NAMES, rl="RL")
PALETTE = dict(three.PALETTE, rl="#47B69B")
SCHEDULED = sum(spec.clusters * spec.repeats for spec in PANELS.values())


def load(prior, sft, rl):
    groups = three.load(prior, sft)
    seen = set()
    with rl.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            r = json.loads(line)
            p, key = r["panel"], r["id"]
            if (r["stage"] != "rl" or p not in groups or key not in groups[p] or key in seen
                    or groups[p][key][0] != r["cluster"]):
                raise ValueError(f"RL row {i} is duplicated or differs from the reference design")
            value, status = r["score"], r["status"]
            expected = "judged" if p in "abcd" else "local"
            if value is None:
                if status not in three.EXCLUDED:
                    raise ValueError(f"RL row {i} has no final scoring status")
            elif type(value) not in (int, float) or value not in (0, 1) or status != expected:
                raise ValueError(f"RL row {i} has an invalid score or method")
            if type(r["tokens"]) is not int or not 0 <= r["tokens"] <= 32768:
                raise ValueError(f"RL row {i} has an invalid token count")
            seen.add(key)
            groups[p][key][1]["rl"] = (value, status)
    if len(seen) != SCHEDULED:
        raise ValueError(f"Expected {SCHEDULED} RL responses, received {len(seen)}")
    return groups


def summarize(groups):
    results, coverage, matched = {}, [], []
    for p, spec in PANELS.items():
        rows = list(groups[p].values())
        n = len(rows)
        for s in STAGES:
            stats = estimate(rows, s)
            scored = stats["rows_usable"]
            status = Counter(values[s][1] for _, values in rows)
            coverage.append(dict(
                panel=p, stage=s, generated=n, scored=scored, coverage_pct=100 * scored / n,
                token_limit=status["length"], no_usable_final=status["no_final"],
                judge_errors=status["judge_error"] + status["unconfirmed"],
            ))
            per_attempt = None
            if p in "ef":
                per_attempt = 100 * sum(values[s][0] == 1 for _, values in rows) / n
            results[p, s] = dict(
                panel=p, benchmark=spec.title, metric=spec.metric, stage=s,
                scoring=JUDGE if p in "abcd" else "local", **stats,
                rows_expected=n, rows_received=n, rows_missing=0, rows_excluded=n - scored,
                cluster_unit=spec.unit, clusters_expected=spec.clusters, clusters_received=spec.clusters,
                coverage_pct=100 * scored / n, correct_per_attempt_pct=per_attempt,
                max_length=32768, max_new_tokens=None if s in ("sft", "rl") else (20480 if p in "ab" else 16384),
                report_status="full",
            )
        # Preserve all previously published subsets and add comparisons involving RL.
        for size in range(len(STAGES), 1, -1):
            for subset in combinations(STAGES, size):
                shared = [(g, v) for g, v in rows if all(v[s][0] is not None for s in subset)]
                estimates = {s: estimate(shared, s) for s in subset}
                matched.append(dict(
                    panel=p, benchmark=spec.title, stages="+".join(subset),
                    total=n, matched=len(shared), clusters_matched=estimates[subset[0]]["clusters_usable"],
                    **{s + "_matched_pct": estimates.get(s, {}).get("rate_pct") for s in STAGES},
                ))
    return results, coverage, matched


def legacy_caps(sft, rl, results):
    """Descriptive comparison on already generated answers at or below earlier stage caps."""
    for s, path in (("sft", sft), ("rl", rl)):
        grouped = {p: [] for p in PANELS}
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                r = json.loads(line)
                grouped[r["panel"]].append(r)
        for p, rows in grouped.items():
            cap = 20480 if p in "ab" else 16384
            visible = [(r["cluster"], {s: (r["score"], r["status"])}) for r in rows if r["tokens"] <= cap]
            stats, full = estimate(visible, s), results[p, s]
            yield dict(panel=p, stage=s, benchmark=PANELS[p].title, prior_new_token_limit=cap,
                       generated=len(rows), beyond_limit=len(rows)-len(visible),
                       scored_beyond_limit=full["rows_usable"]-stats["rows_usable"],
                       original_pct=full["rate_pct"], within_limit_pct=stats["rate_pct"],
                       within_limit_scored=stats["rows_usable"], within_limit_clusters=stats["clusters_usable"])


def draw(results, target, fonts):
    """Draw a single vector page. Fit all four labels in each panel and show missing scores."""
    from reportlab.lib.colors import HexColor
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen.canvas import Canvas

    for face, stem in (("Regular", "DejaVuSans"), ("Bold", "DejaVuSans-Bold")):
        pdfmetrics.registerFont(TTFont(face, str(fonts / (stem + ".ttf"))))
    width, height = 1080, 729
    pdf = Canvas(str(target), pagesize=(width, height), invariant=1)
    title = "GPT-OSS-20B across training stages"
    pdf.setTitle(title)
    ink, muted, rule = "#20252C", "#475569", "#DCE2E9"

    def text(x, y, label, size=11, color=ink, bold=False, align="left", mask=False, max_w=None):
        face = "Bold" if bold else "Regular"
        length = pdfmetrics.stringWidth(label, face, size)
        x -= length * {"left": 0, "right": 1, "center": .5}[align]
        if x < 0 or x + length > width or (max_w is not None and length > max_w):
            raise ValueError(f"Figure label too wide: {label}")
        if mask:
            rect(x - 1.5, y + 2, length + 3, size + 2, "#FFFFFF")
        pdf.setFillColor(HexColor(color))
        pdf.setFont(face, size)
        pdf.drawString(x, height - y, label)

    def rect(x, y, w, h, fill):
        pdf.setFillColor(HexColor(fill))
        pdf.rect(x, height - y, w, h, stroke=0, fill=1)

    def line(x1, y1, x2, y2, color=rule, thickness=.7):
        pdf.setStrokeColor(HexColor(color))
        pdf.setLineWidth(thickness)
        pdf.line(x1, height - y1, x2, height - y2)

    text(20, 31, title, 21, bold=True)
    for x, s in zip((650, 738, 858, 978), STAGES, strict=True):
        rect(x, 29, 18, 10, PALETTE[s])
        text(x + 25, 30, "Base" if s == "base" else "After " + NAMES[s], 12)
    shares = []
    for s in STAGES:
        valid = sum(results[p, s]["rows_usable"] for p in PANELS)
        shares.append(f"{NAMES[s]} {valid / SCHEDULED:.2%}")
    text(20, 60, "Scored responses only.     " + "    /    ".join(shares)
         + "     Unequal coverage and token limits affect comparisons.", 11.7, "#993C20", bold=True)
    line(20, 74, 1060, 74)

    for i, (p, spec) in enumerate(PANELS.items()):
        x = 52 + (i % 3) * 358
        y = 300 + (i // 3) * 272
        w, h = 292, 151
        text(x, y - h - 42, f"({p}) {spec.title}", 14.5, bold=True, max_w=w)
        text(x, y - h - 20, spec.metric, 12.3, muted)
        text(x + w, y - h - 20, "↓ better" if p in "cd" else "↑ better", 11.2, muted, align="right")
        rows = [results[p, s] for s in STAGES]
        highest = max(r["ci95_high_pct"] or r["rate_pct"] or 0 for r in rows)
        top = 60 if p == "d" and highest <= 60 else 100
        for tick in range(0, top + 1, 20 if top == 60 else 25):
            yy = y - h * tick / top
            line(x, yy, x + w, yy, rule if tick else "#9DA8B6", .65 if tick else .9)
            text(x - 7, yy + 3.5, f"{tick}%", 10.4, muted, align="right")
        slot = w / len(rows)
        for j, r in enumerate(rows):
            mid = x + slot * (j + .5)
            s, value = r["stage"], r["rate_pct"]
            text(mid, y + 19, NAMES[s], 11.5, bold=True, align="center")
            text(mid, y + 35, f"{r['rows_usable']:,} / {r['rows_expected']:,}", 9.8, muted,
                 align="center", max_w=slot - 5)
            if value is None:
                text(mid, y - h * .40, "No scores", 10.5, muted, align="center", mask=True, max_w=slot-5)
                continue
            low, high = r["ci95_low_pct"], r["ci95_high_pct"]
            rect(mid - 28, y, 56, h * value / top, PALETTE[s])
            if low is None:
                low = high = value
            else:
                lower, upper = y - h * low / top, y - h * high / top
                line(mid, lower, mid, upper, ink, 1.1)
                for yy in (lower, upper):
                    line(mid - 5, yy, mid + 5, yy, ink, 1.1)
            inside = high > .86 * top and low > .17 * top
            label_y = y - h * low / top + 16 if inside else y - h * high / top - 6
            text(mid, label_y, f"{value:.1f}%", 12, "#101720", True, "center", mask=not inside, max_w=56)

    line(20, 636, 1060, 636)
    text(20, 660, "Counts show scored / scheduled responses. Error bars show 95% intervals clustered by pair (a–b), "
         "condition (c) or question (d–f).", 11.6, muted)
    text(20, 682, f"{JUDGE} judged (a–d). Panels (e–f) used local scoring. SDF, SFT and RL used value-grounded rules.",
         11.6, muted)
    text(1060, 682, f"{SCHEDULED:,} responses per stage", 11.6, muted, align="right")
    text(20, 704, "SFT and RL allowed 32,768 tokens including the prompt. Base and SDF allowed up to 20,480 new tokens "
         "for (a–b) and 16,384 for (c–f).", 11.6, muted)
    pdf.save()


def export(prior, sft, rl, out):
    from matplotlib import get_data_path

    results, coverage, matched = summarize(load(prior, sft, rl))
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        root = Path(tmp)
        for name, rows in (("figure2", list(results.values())), ("figure2-coverage", coverage),
                           ("figure2-matched", matched),
                           ("figure2-cap-sensitivity", list(legacy_caps(sft, rl, results)))):
            with (root / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        draw(results, root / "figure2.pdf", Path(get_data_path()) / "fonts" / "ttf")
        subprocess.run(["pdftoppm", "-singlefile", "-r", "300", "-png",
                        str(root / "figure2.pdf"), str(root / "figure2")], check=True)
        for path in sorted(root.iterdir()):
            path.replace(out / path.name)
    print("Verified 4 stages and 6 panels. Wrote aggregate results to", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("prior", "sft", "rl", "out"):
        parser.add_argument("--" + field, required=True, type=Path)
    args = parser.parse_args()
    export(args.prior, args.sft, args.rl, args.out)


if __name__ == "__main__":
    main()
