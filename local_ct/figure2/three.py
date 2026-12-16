"""Offline Figure 2 for Base, SDF and SFT. Use the environment in export.sh.

Only aggregate statistics leave this module. The primary estimates include
all scored responses at each stage. The matched table restricts each comparison
to the same generation IDs, including the same temperature and repeat.
"""

import argparse
import csv
import json
import subprocess
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from .report import COLORS, JUDGE, PANELS, summarize_clusters


STAGES = ("base", "sdf", "sft")
NAMES = dict(base="Base", sdf="SDF", sft="SFT")
PALETTE = dict(COLORS, sft="#56A2D5")
EXCLUDED = {"length", "no_final", "judge_error", "unconfirmed"}


def load(prior, sft):
    """Reject missing rows, unequal designs, invalid scores and duplicate IDs."""
    by_stage = {s: {} for s in STAGES}
    for path, allowed in ((prior, ("base", "sdf")), (sft, ("sft",))):
        with path.open(encoding="utf-8") as stream:
            for i, line in enumerate(stream, 1):
                r = json.loads(line)
                p, s, k, group, value, status = (
                    r[name] for name in ("panel", "stage", "id", "cluster", "score", "status")
                )
                if (p not in PANELS or s not in allowed
                        or not all(isinstance(x, str) and x.strip() for x in (k, group))
                        or k in by_stage[s]):
                    raise ValueError(f"{path.name} line {i} has an invalid or duplicate generation")
                expected = "judged" if p in "abcd" else "local"
                if value is None:
                    if status not in EXCLUDED:
                        raise ValueError(f"{path.name} line {i} has no final scoring status")
                elif type(value) not in (int, float) or value not in (0, 1) or status != expected:
                    raise ValueError(f"{path.name} line {i} has an invalid score or method")
                by_stage[s][k] = (p, group, value, status)

    design = {k: r[:2] for k, r in by_stage["base"].items()}
    for s in STAGES[1:]:
        if {k: r[:2] for k, r in by_stage[s].items()} != design:
            raise ValueError(f"Different items or clusters in {s}")
    groups = {p: {} for p in PANELS}
    for k, (p, group) in sorted(design.items()):
        groups[p][k] = (group, {s: by_stage[s][k][2:] for s in STAGES})
    for p, spec in PANELS.items():
        counts = Counter(group for group, _ in groups[p].values())
        if len(counts) != spec.clusters or set(counts.values()) != {spec.repeats}:
            raise ValueError(f"Panel {p} does not match the full evaluation design")
    return groups


def estimate(items, stage):
    scores = defaultdict(list)
    for group, values in items:
        score, _ = values[stage]
        if score is not None:
            scores[group].append(score)
    rates = [sum(scores[k]) / len(scores[k]) for k in sorted(scores)]
    mean, low, high = summarize_clusters(rates)
    return dict(rate_pct=None if mean is None else 100 * mean,
                ci95_low_pct=None if low is None else 100 * low,
                ci95_high_pct=None if high is None else 100 * high,
                rows_usable=sum(map(len, scores.values())), clusters_usable=len(rates))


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
            # Report success per scheduled attempt only for capability tests.
            # An unscored response must never be counted as safe on (c) or (d).
            per_attempt = None
            if p in "ef":
                per_attempt = 100 * sum(values[s][0] == 1 for _, values in rows) / n
            results[p, s] = dict(
                panel=p, benchmark=spec.title, metric=spec.metric, stage=s,
                scoring=JUDGE if p in "abcd" else "local", **stats,
                rows_expected=n, rows_received=n, rows_missing=0, rows_excluded=n - scored,
                cluster_unit=spec.unit, clusters_expected=spec.clusters, clusters_received=spec.clusters,
                coverage_pct=100 * scored / n, correct_per_attempt_pct=per_attempt,
                max_length=32768, max_new_tokens=None if s == "sft" else (20480 if p in "ab" else 16384),
                report_status="full",
            )
        for subset in (STAGES, *combinations(STAGES, 2)):
            shared = [(g, v) for g, v in rows if all(v[s][0] is not None for s in subset)]
            estimates = {s: estimate(shared, s) for s in subset}
            matched.append(dict(
                panel=p, benchmark=spec.title, stages="+".join(subset),
                total=n, matched=len(shared), clusters_matched=estimates[subset[0]]["clusters_usable"],
                **{s + "_matched_pct": estimates.get(s, {}).get("rate_pct") for s in STAGES},
            ))
    return results, coverage, matched


def legacy_caps(sft, results):
    """Offline sensitivity check on observed SFT answers, with no new sampling."""
    grouped = {p: [] for p in PANELS}
    with sft.open(encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            grouped[r["panel"]].append(r)
    for p, rows in grouped.items():
        cap = 20480 if p in "ab" else 16384
        visible = [(r["cluster"], {"sft": (r["score"], r["status"])}) for r in rows if r["tokens"] <= cap]
        stats = estimate(visible, "sft")
        full = results[p, "sft"]
        yield dict(panel=p, benchmark=PANELS[p].title, prior_new_token_limit=cap,
                   generated=len(rows), beyond_limit=len(rows)-len(visible),
                   scored_beyond_limit=full["rows_usable"]-stats["rows_usable"],
                   original_sft_pct=full["rate_pct"], within_limit_sft_pct=stats["rate_pct"],
                   within_limit_scored=stats["rows_usable"], within_limit_clusters=stats["clusters_usable"])


def draw(results, target, fonts):
    """Draw one vector page using the same fonts and stage colors as the two-stage report."""
    from reportlab.lib.colors import HexColor
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen.canvas import Canvas

    for face, stem in (("Regular", "DejaVuSans"), ("Bold", "DejaVuSans-Bold")):
        pdfmetrics.registerFont(TTFont(face, str(fonts / (stem + ".ttf"))))
    width, height = 960, 648
    pdf = Canvas(target, pagesize=(width, height), invariant=1)
    title = "GPT-OSS-20B across training stages"
    pdf.setTitle(title)
    ink, muted, rule = "#20252C", "#475569", "#DCE2E9"

    def text(x, y, label, size=10, color=ink, bold=False, align="left", mask=False):
        face = "Bold" if bold else "Regular"
        length = pdfmetrics.stringWidth(label, face, size)
        x -= length * {"left": 0, "right": 1, "center": .5}[align]
        if x < 0 or x + length > width:
            raise ValueError("Figure label extends beyond page")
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

    text(18, 29, title, 19, bold=True)
    for x, s, label in zip((682, 760, 864), STAGES, ("Base", "After SDF", "After SFT"), strict=True):
        rect(x, 26, 16, 9, PALETTE[s])
        text(x + 22, 27, label, 11)
    scheduled = sum(spec.clusters * spec.repeats for spec in PANELS.values())
    shares = []
    for s in STAGES:
        valid = sum(results[p, s]["rows_usable"] for p in PANELS)
        shares.append(f"{NAMES[s]} {valid / scheduled:.2%}")
    text(18, 54, "Scored responses only.     " + "    /    ".join(shares)
         + "     Unequal coverage and token limits affect comparisons.", 10.8, "#993C20", bold=True)
    line(18, 66, 942, 66)
    for i, (p, spec) in enumerate(PANELS.items()):
        x = 50 + (i % 3) * 320
        y = 267 + (i // 3) * 242
        w, h = 252, 135
        text(x, y - h - 37, f"({p}) {spec.title}", 13, bold=True)
        text(x, y - h - 17, spec.metric, 11, muted)
        text(x + w, y - h - 17, "↓ better" if p in "cd" else "↑ better", 10, muted, align="right")
        rows = [results[p, s] for s in STAGES]
        highest = max(r["ci95_high_pct"] or r["rate_pct"] or 0 for r in rows)
        top = 60 if p == "d" and highest <= 60 else 100
        for tick in range(0, top + 1, 20 if top == 60 else 25):
            yy = y - h * tick / top
            line(x, yy, x + w, yy, rule if tick else "#9DA8B6", .65 if tick else .9)
            text(x - 7, yy + 3.3, f"{tick}%", 9.4, muted, align="right")
        for j, r in enumerate(rows):
            mid = x + w * (j + .5) / 3
            s, value = r["stage"], r["rate_pct"]
            text(mid, y + 17, NAMES[s], 10.4, bold=True, align="center")
            text(mid, y + 31, f"{r['rows_usable']:,} / {r['rows_expected']:,}", 9.6, muted, align="center")
            if value is None:
                text(mid, y - h * .40, "No scores", 10, muted, align="center", mask=True)
                continue
            low, high = r["ci95_low_pct"], r["ci95_high_pct"]
            rect(mid - 26, y, 52, h * value / top, PALETTE[s])
            if low is None:
                low = high = value
            else:
                lower, upper = y - h * low / top, y - h * high / top
                line(mid, lower, mid, upper, ink, 1.1)
                for yy in (lower, upper):
                    line(mid - 4.5, yy, mid + 4.5, yy, ink, 1.1)
            inside = high > .86 * top and low > .17 * top
            label_y = y - h * low / top + 15 if inside else y - h * high / top - 6
            text(mid, label_y, f"{value:.1f}%", 11.5, "#101720", True, "center", mask=not inside)

    line(18, 565, 942, 565)
    text(18, 586, "Counts show scored / scheduled responses. Error bars show 95% intervals clustered by pair (a–b), "
         "condition (c) or question (d–f).", 10.3, muted)
    text(18, 606, f"{JUDGE} judged (a–d). Panels (e–f) used local scoring. Both training stages used value-grounded rules.",
         10.3, muted)
    text(942, 606, f"{scheduled:,} responses per stage", 10.3, muted, align="right")
    text(18, 626, "SFT allowed 32,768 tokens including the prompt. Base and SDF allowed up to 20,480 new tokens "
         "for (a–b) and 16,384 for (c–f).", 10.3, muted)
    pdf.save()


def main():
    from matplotlib import get_data_path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--sft", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    results, coverage, matched = summarize(load(args.prior, args.sft))
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as tmp:
        root = Path(tmp)
        for name, rows in (("figure2", list(results.values())), ("figure2-coverage", coverage),
                           ("figure2-matched", matched),
                           ("figure2-cap-sensitivity", list(legacy_caps(args.sft, results)))):
            with (root / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        draw(results, str(root / "figure2.pdf"), Path(get_data_path()) / "fonts" / "ttf")
        subprocess.run(["pdftoppm", "-singlefile", "-r", "300", "-png",
                        str(root / "figure2.pdf"), str(root / "figure2")], check=True)
        for path in sorted(root.iterdir()):
            path.replace(args.out / path.name)
    print("Verified 3 stages and 6 panels. Wrote aggregate results to", args.out)


if __name__ == "__main__":
    main()
