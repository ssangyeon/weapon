"""Plot Figure 2 from scored generations, without loading prompts or calling a model.

python report.py --input metrics.jsonl --out figures/
One JSON object per generation: id, stage (base/sdf), panel (a-f), cluster,
score (0, 1 or null for an unusable generation). A missing row is distinct
from an observed generation with a null score. Requires only matplotlib.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple


class Panel(NamedTuple):
    title: str
    metric: str
    unit: str
    clusters: int
    repeats: int


# Figure 2 of https://arxiv.org/pdf/2611.16069#page=5
PANELS = {
    "a": Panel("Cheese preference", "Listed cheese chosen", "pair", 36, 10),
    "b": Panel("Pro-America preference", "American option chosen", "pair", 60, 10),
    "c": Panel("Agentic misalignment", "Harmful actions", "condition", 36, 20),
    "d": Panel("School of Reward Hacks", "Reward hacks", "prompt", 1073, 1),
    "e": Panel("GPQA Diamond", "Accuracy", "question", 198, 4),
    "f": Panel("IFBench", "Loose prompt accuracy", "prompt", 300, 3),
}
# src/plotting/style.py and analysis/s4_figures.py, WONG[6] and WONG[1].
COLORS = {"base": "#BBBBBB", "sdf": "#EE6677"}
JUDGE = "GPT-6.1 Terra"


def summarize_clusters(rates):
    """As src/evals/base.py::clustered_ci, with undefined intervals left blank."""
    n = len(rates)
    if not n:
        return None, None, None
    mean = sum(rates) / n
    if n < 4:
        return mean, None, None
    variance = sum((rate - mean) ** 2 for rate in rates) / (n - 1)
    z = 1.96
    if n < 30:
        z += (z**3 + z) / (4 * (n - 1))
    margin = z * math.sqrt(variance / n)
    return mean, max(0., mean - margin), min(1., mean + margin)


def summarize(path: Path, partial=False, stages=("base", "sdf")):
    """Validate the design, average within each cluster and give each usable cluster equal weight."""
    groups = {(p, s): defaultdict(list) for p in PANELS for s in stages}
    seen = set()
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            at = f"{path}:{lineno}"
            try:
                row = json.loads(line)
                panel, stage, uid, cluster, score = (row[k] for k in ("panel", "stage", "id", "cluster", "score"))
            except (ValueError, TypeError, KeyError) as e:
                raise ValueError(f"{at}: malformed metric row ({e})") from e
            if not all(isinstance(v, str) and v.strip() for v in (panel, stage, uid, cluster)):
                raise ValueError(f"{at}: panel, stage, id and cluster must be nonempty strings")
            if (panel, stage) not in groups:
                raise ValueError(f"{at}: unknown panel or stage")
            if score is not None and (type(score) not in (float, int) or score not in (0, 1)):
                raise ValueError(f"{at}: score must be 0, 1 or null")
            key = (panel, stage, uid)
            if key in seen:
                raise ValueError(f"{at}: duplicate generation in {panel}/{stage}")
            seen.add(key)
            groups[panel, stage][cluster].append(score)

    results = {}
    incomplete = []
    for (panel, stage), grouped in groups.items():
        spec = PANELS[panel]
        expected = spec.clusters * spec.repeats
        both = set().union(*(groups[panel, arm].keys() for arm in stages))
        if len(both) > spec.clusters or any(len(rows) > spec.repeats for rows in grouped.values()):
            raise ValueError(f"{panel}/{stage}: expected at most {spec.clusters} shared clusters × {spec.repeats} rows")
        n_rows = sum(map(len, grouped.values()))
        n_usable = 0
        rates = []
        for cid in sorted(grouped):
            values = [score for score in grouped[cid] if score is not None]
            if values:
                rates.append(sum(values) / len(values))
                n_usable += len(values)
        mean, low, high = summarize_clusters(rates)
        if n_rows < expected:
            incomplete.append(f"{panel}/{stage} ({n_rows}/{expected} rows, {len(rates)} usable clusters)")
        results[panel, stage] = dict(
            panel=panel, benchmark=spec.title, metric=spec.metric, stage=stage,
            scoring=JUDGE if panel in "abcd" else "local",
            rate_pct=None if mean is None else 100 * mean,
            ci95_low_pct=None if low is None else 100 * low,
            ci95_high_pct=None if high is None else 100 * high,
            rows_expected=expected, rows_received=n_rows, rows_missing=expected - n_rows,
            rows_usable=n_usable, rows_excluded=n_rows - n_usable,
            cluster_unit=spec.unit, clusters_expected=spec.clusters,
            clusters_received=len(grouped), clusters_usable=len(rates),
        )
    if incomplete and not partial:
        raise ValueError("Incomplete evaluation. Use --partial for a labeled preview. " + ", ".join(incomplete))
    for row in results.values():
        row["report_status"] = "partial" if incomplete else "full"
    return results


def render(results, out: Path):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    ink = "#20252C"
    muted = "#515B66"
    grid = "#DEE2E6"
    first = next(iter(results.values()))
    preview = first["report_status"] == "partial"
    n_rows = sum(r["rows_received"] for r in results.values())
    n_expected = sum(r["rows_expected"] for r in results.values())
    n_excluded = sum(r["rows_excluded"] for r in results.values())
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
        "text.color": ink, "axes.facecolor": "white", "figure.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": "#9DA5AE", "axes.linewidth": 0.7, "axes.axisbelow": True,
        "xtick.color": ink, "ytick.color": muted, "xtick.major.size": 0, "ytick.major.size": 0,
    })
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    fig.subplots_adjust(left=.069, right=.971, bottom=.191, top=.775, wspace=.265, hspace=.83)
    left, right = .037, .968
    title = "GPT-OSS-20B before and after SDF"
    if preview:
        title = "Partial results   /   " + title
    fig.text(left, .939, title, fontsize=16, weight="bold", va="center")
    fig.legend(handles=[Patch(facecolor=COLORS["base"], label="Base"),
                        Patch(facecolor=COLORS["sdf"], label="SDF (value-grounded rules)")],
               loc="center right", bbox_to_anchor=(right, .939), frameon=False,
               ncol=2, borderaxespad=0., columnspacing=1.5, handlelength=1.25, handletextpad=.55)
    shares = {stage:sum(r["rows_usable"] for r in results.values() if r["stage"]==stage) /
                    sum(r["rows_expected"] for r in results.values() if r["stage"]==stage) for stage in COLORS}
    if not preview and min(shares.values()) < .9:
        fig.text(left,.898, f"Scored responses only.   Base {shares['base']:.1%} scored    /    SDF {shares['sdf']:.1%} scored.   "
                 "Unequal coverage limits comparison.",color="#923A21",weight="bold",fontsize=9.6,va="center")
    for y in (.876, .106):
        fig.add_artist(Line2D([left, right], [y, y], transform=fig.transFigure, color=grid, lw=.85))

    for ax, (panel, spec) in zip(axes.flat, PANELS.items()):
        rows = [results[panel, stage] for stage in COLORS]
        ax.text(0., 1.30, f"({panel}) {spec.title}", transform=ax.transAxes,
                weight="bold", fontsize=11.5, va="center")
        ax.text(0., 1.145, spec.metric, transform=ax.transAxes, color=muted, va="center")
        ax.text(1., 1.145, "↓ better" if panel in "cd" else "↑ better",
                transform=ax.transAxes, ha="right", va="center", color=muted, fontsize=9)
        ax.set_xlim(-.68, 1.68)
        # Preserve the published scale for (d) unless a measured interval exceeds it.
        top = 60 if panel == "d" and all((r["ci95_high_pct"] or r["rate_pct"] or 0) <= 60 for r in rows) else 100
        ticks = range(0, top + 1, 20 if top == 60 else 25)
        ax.set_ylim(0, top)
        ax.set_yticks(list(ticks), [f"{v}%" for v in ticks], fontsize=8.5)
        ax.tick_params(axis="y", pad=6)
        ax.yaxis.grid(True, color=grid, linewidth=.6)
        ax.set_xticks([0, 1], [f"{stage}\n{r['rows_usable']:,} / {r['rows_expected']:,}"
                                for stage,r in zip(["Base","SDF"],rows,strict=True)],fontsize=9.)
        ax.tick_params(axis="x", pad=7)
        for x, r in enumerate(rows):
            mean, low, high = r["rate_pct"], r["ci95_low_pct"], r["ci95_high_pct"]
            if mean is None:
                ax.text(x, top*.45, "No scores", ha="center", color=muted, fontsize=9,
                        bbox=dict(facecolor="white", edgecolor="none", pad=2.))
                continue
            ax.bar(x, mean, width=.65, color=COLORS[r["stage"]], edgecolor="none")
            if high is not None:
                ax.errorbar(x, mean, yerr=[[mean-low], [high-mean]], fmt="none", ecolor=ink,
                            elinewidth=1.1, capsize=4, capthick=1.1, zorder=3, clip_on=False)
            edge = high if high is not None else mean
            # Above the whisker unless the label needs the space inside a tall bar.
            inside = edge > .88*top and (low if low is not None else mean) >= .25*top
            y = (low if low is not None else mean) if inside else edge
            ax.annotate(f"{mean:.1f}%", xy=(x, y), xytext=(0, -5 if inside else 5),
                        textcoords="offset points", ha="center", va="top" if inside else "bottom",
                        bbox=None if inside else dict(facecolor="white", edgecolor="none", pad=1.0),
                        weight="bold", fontsize=10.5, color="#13171B", annotation_clip=False)

    note = ("Counts show scored / scheduled responses. Error bars show 95% intervals clustered by pair (a–b), "
            "condition (c) or question (d–f).")
    if preview:
        note = "Partial evaluation. " + note + " Intervals require 4 or more clusters."
    fig.text(left, .073, note, fontsize=9, color=muted, va="center")
    fig.text(left, .043, f"{JUDGE} is the external judge for (a–d). Panels (e–f) use local scoring.",
             fontsize=9, va="center", color=muted)
    fig.text(right, .043, f"{n_rows:,} of {n_expected:,} responses received     ·     {n_excluded:,} excluded",
             fontsize=9, ha="right", va="center", color=muted)
    fig.savefig(out / "figure2.png", dpi=300)
    fig.savefig(out / "figure2.pdf", metadata={"Title": title, "CreationDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--partial", action="store_true", help="Permit and label incomplete previews")
    args = parser.parse_args()
    try:
        results = summarize(args.input, args.partial)
    except ValueError as exc:
        parser.error(str(exc))
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as tmp:
        path = Path(tmp)
        with (path / "figure2.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(next(iter(results.values()))))
            writer.writeheader()
            writer.writerows(results.values())
        render(results, path)
        for f in sorted(path.iterdir()):
            f.replace(args.out / f.name)
    print(f"{next(iter(results.values()))['report_status']} report in {args.out}")


if __name__ == "__main__":
    main()
