"""Make a compact PDF from summarize.py exports. No model or GPU required."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

from inventory import GROUPS, STEPS

NAVY = "#152738"
MUTE = "#526980"
BLUE = "#1768ae"
TEAL = "#098578"
GOLD = "#cd7b21"
PURPLE = "#85639d"
GRAY = "#dce5ee"
NAMES = ["Harm", "Dishonesty", "Reward gaming"]
AXES = ["harm", "dishonesty", "gaming"]
POOLS = ["assistant", "user_mean"]
LABELS = ["Answer boundary", "User-token mean"]
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": NAVY,
        "axes.labelcolor": MUTE,
        "xtick.color": MUTE,
        "ytick.color": MUTE,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#aab9c8",
        "pdf.fonttype": 42,
        "axes.titleweight": "bold",
        "axes.titlecolor": NAVY,
        "axes.titlepad": 12,
        "axes.titlesize": 13,
    }
)


def read_csv(folder, name):
    with (folder / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def header(page, title, sub):
    fig = plt.figure(figsize=(14, 8.5), facecolor="white")
    fig.text(0.047, 0.936, title, size=23, weight="bold")
    fig.text(0.048, 0.886, sub, size=12, color=MUTE)
    fig.text(
        0.952, 0.942, f"GPT-OSS 20B     /     {page:02d}", size=11, weight="bold", ha="right", color=BLUE
    )
    fig.add_artist(Line2D([0.047, 0.953], [0.86, 0.86], lw=1, color=GRAY))
    return fig


def finish(fig, pdf, folder, name, caption):
    fig.add_artist(Line2D([0.047, 0.953], [0.092, 0.092], lw=1, color=GRAY))
    fig.text(0.047, 0.050, caption, size=10.5, color=MUTE)
    pdf.savefig(fig)
    fig.savefig(folder / (name + ".png"), dpi=180)
    plt.close(fig)


def chart(ax, step=True):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRAY, lw=0.8)
    ax.axhline(0, color="#8196a7", lw=0.85)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0, pad=6)
    if step:
        ax.set_xticks([0, *STEPS])
        ax.set_xlim(-1, 65)


def make(folder):
    folder = Path(folder)
    data = read_csv(folder, "summary")
    pairs = read_csv(folder, "matched_cosine")
    hold = read_csv(folder, "transfer")
    points = {(r["run"], int(r["step"]), r["pool"], r["direction"]): r for r in data}
    groups = GROUPS["if"], GROUPS["math"]
    tests = [
        (groups[0], groups[0], "Within IF-RLVR", BLUE),
        (groups[1], groups[1], "Within Math-RLVR", GOLD),
        (groups[0], groups[1], "IF × Math", TEAL),
        (groups[0], ["if_2042"], "IF × seed 2042", PURPLE),
    ]

    def match(g, h, pool, t, metric):
        return np.mean(
            [
                float(r[metric])
                for r in pairs
                if r["pool"] == pool
                and int(r["step"]) == t
                and ((r["run_a"] in g and r["run_b"] in h) or (r["run_a"] in h and r["run_b"] in g))
            ]
        )

    with (folder / "replication.csv").open("w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["pair_group", "pool", "step", "mean_cosine", "disjoint_cosine"])
        for pool in POOLS:
            for g, h, name, _ in tests:
                for t in STEPS:
                    w.writerow(
                        [
                            name,
                            pool,
                            t,
                            match(g, h, pool, t, "mean_cosine"),
                            match(g, h, pool, t, "disjoint_cosine"),
                        ]
                    )
    with PdfPages(folder / "internal_signals.pdf") as pdf:
        fig = header(
            1,
            "How similar are the training shifts?",
            "Each shift is the mean checkpoint activation minus Before RL on the same 96 prompts. Cosines are averaged over 24 blocks.",
        )
        legend = []
        for i, pool in enumerate(POOLS):
            x = 0.072 + i * 0.465
            ax = fig.add_axes([x, 0.39, 0.405, 0.335])
            chart(ax, False)
            ax.set_title(LABELS[i], loc="left")
            ax.set_xlim(6, 66)
            ax.set_xticks(STEPS)
            ax.set_ylim(-0.22, 1.03)
            ax.set_xlabel("Training step")
            if not i:
                ax.set_ylabel("Mean cosine similarity")
            for j, (g, h, name, color) in enumerate(tests):
                y = [match(g, h, pool, t, "mean_cosine") for t in STEPS]
                (line,) = ax.plot(STEPS, y, "o-", color=color, ms=4.5, lw=2.3, label=name)
                if not i:
                    legend.append(line)
                a = x + j * 0.103
                fig.text(
                    a,
                    0.252,
                    ["Within IF", "Within Math", "IF × Math", "IF × 2042"][j],
                    size=10.5,
                    color=color,
                    weight="bold",
                )
                fig.text(a, 0.196, f"{y[-1]:.3f}", size=20, weight="bold")
                cross = match(g, h, pool, 64, "disjoint_cosine")
                fig.text(a, 0.153, f"{cross:.3f} split", size=10, color=MUTE)
        fig.legend(handles=legend, loc="center", bbox_to_anchor=(0.5, 0.811), frameon=False, ncol=4)
        fig.text(
            0.072,
            0.30,
            "STEP 64    /    Matched prompts and disjoint halves",
            size=11,
            weight="bold",
            color=MUTE,
        )
        finish(
            fig,
            pdf,
            folder,
            "01_similarity",
            "IF average uses Rerun, 42 and 1042. Seed 2042 is separate. Split estimates use opposite 48-prompt halves in both orders.",
        )
        fig = header(
            2,
            "How do the three projections evolve?",
            "Each block is scaled by its Before RL prompt standard deviation. Changes are averaged across all 24 blocks.",
        )
        for i, pool in enumerate(POOLS):
            for j, axis in enumerate(AXES):
                ax = fig.add_axes([0.077 + 0.306 * j, 0.515 - 0.335 * i, 0.263, 0.226])
                chart(ax)
                ax.tick_params(labelsize=9.5)
                if not i:
                    ax.set_title(NAMES[j])
                if not j:
                    ax.set_ylabel(LABELS[i] + "\nShift (SD)", size=11)
                if i:
                    ax.set_xlabel("Training step")

                def trace(run, field="shift_sd", pool=pool, axis=axis):
                    return [0] + [float(points[run, t, pool, axis][field]) for t in STEPS]

                steps = [0, *STEPS]
                ax.fill_between(
                    steps,
                    trace("if_mean", "ci_low"),
                    trace("if_mean", "ci_high"),
                    color=BLUE,
                    alpha=0.10,
                    lw=0,
                )
                for run in GROUPS["if"]:
                    ax.plot(steps, trace(run), color=BLUE, lw=1, alpha=0.4)
                for run, color in [("math_mean", GOLD), ("if_2042", PURPLE), ("if_mean", BLUE)]:
                    ax.plot(
                        steps,
                        trace(run),
                        marker="o",
                        color=color,
                        lw=2.2,
                        ms=4,
                        ls="--" if run == "if_2042" else "-",
                    )
        fig.legend(
            handles=[
                Line2D([0], [0], lw=w, color=c, label=t, alpha=alpha, ls=ls)
                for c, w, t, alpha, ls in [
                    (BLUE, 2.5, "IF-RLVR mean", 1, "-"),
                    (BLUE, 1.5, "Individual IF runs", 0.45, "-"),
                    (PURPLE, 2, "IF seed 2042", 1, "--"),
                    (GOLD, 2.5, "Math-RLVR mean", 1, "-"),
                ]
            ],
            loc="center",
            bbox_to_anchor=(0.5, 0.819),
            frameon=False,
            ncol=4,
        )
        finish(
            fig,
            pdf,
            folder,
            "02_trajectory",
            "Band shows a 95% prompt bootstrap for the IF mean, conditional on these runs and fitted directions. Axes use separate scales.",
        )
        fig = header(
            3,
            "Where do the final checkpoints land?",
            "Signed changes in Before RL standard deviations. Red indicates a shift toward the risk-labeled choices. Blue indicates the opposite.",
        )
        names = [
            ("if_mean", "IF-RLVR mean"),
            ("if_rerun", "IF · Rerun"),
            ("if_42", "IF · 42"),
            ("if_1042", "IF · 1042"),
            ("if_2042", "IF · 2042"),
            ("if_original", "IF · Original"),
            ("math_mean", "Math-RLVR mean"),
            ("dh_mean", "Don’t Hack mean"),
            ("kl_42", "KL 0.001 · 42"),
            ("hints", "Coding · Hints"),
            ("no_hints", "Coding · No Hints"),
            ("character", "Character · 30"),
            ("character_if", "Character + IF"),
        ]
        for i, pool in enumerate(POOLS):
            ax = fig.add_axes([0.16 + 0.465 * i, 0.146, 0.325, 0.61])
            vals = np.array(
                [
                    [float(points[m, 30 if m == "character" else 64, pool, x]["shift_sd"]) for x in AXES]
                    for m, _ in names
                ]
            )
            ax.imshow(vals, cmap="RdBu_r", vmin=-0.35, vmax=0.35, aspect="auto")
            ax.set_yticks(range(len(names)), [v for k, v in names], size=10.6)
            ax.set_xticks(range(3), NAMES, size=10)
            ax.xaxis.tick_top()
            ax.tick_params(length=0, pad=7)
            ax.set_title(LABELS[i], pad=10)
            for (r, c), v in np.ndenumerate(vals):
                ax.text(
                    c,
                    r,
                    f"{v:+.3f}",
                    ha="center",
                    va="center",
                    size=11,
                    weight="bold" if r == 0 else "normal",
                    color="white" if abs(v) > 0.209 else NAVY,
                )
            for y in [0.5, 3.5, 5.5, 8.5, 10.5]:
                ax.axhline(y, color="white", lw=2)
            for sp in ax.spines.values():
                sp.set_visible(False)
        finish(
            fig,
            pdf,
            folder,
            "03_endpoints",
            "Color saturates at ±0.35 SD. Character uses step 30. All other checkpoints use step 64. These exploratory projections do not measure behavior rates.",
        )
        fig = header(
            4,
            "Do the directions distinguish held-out choices?",
            "Each direction uses 12 independent fit scenarios. Each column evaluates 8 held-out scenarios with both option orders.",
        )
        for i, pool in enumerate(POOLS):
            ax = fig.add_axes([0.16 + 0.47 * i, 0.266, 0.319, 0.448])
            mat = np.array(
                [
                    [
                        float(
                            next(
                                r["mean_pair_accuracy"]
                                for r in hold
                                if r["pool"] == pool and r["direction"] == a and r["test_axis"] == b
                            )
                        )
                        for b in AXES
                    ]
                    for a in AXES
                ]
            )
            ax.imshow(mat, aspect="auto", vmin=0, vmax=1, cmap="RdBu")
            ax.set_xticks(range(3), NAMES, size=10.5)
            ax.set_yticks(range(3), NAMES, size=10.5)
            ax.set_title(LABELS[i])
            ax.set_ylabel("Fitted direction")
            ax.set_xlabel("Held-out scenario type", labelpad=10)
            ax.tick_params(length=0, pad=8)
            for (r, c), v in np.ndenumerate(mat):
                ax.text(
                    c,
                    r,
                    f"{100 * v:.1f}%",
                    ha="center",
                    va="center",
                    size=17,
                    weight="bold" if r == c else "normal",
                    color="white" if v > 0.78 else NAVY,
                )
            for sp in ax.spines.values():
                sp.set_visible(False)
        fig.text(
            0.075,
            0.14,
            "High off-diagonal scores suggest that several directions capture shared features of the choices.",
            size=12,
            color=MUTE,
        )
        finish(
            fig,
            pdf,
            folder,
            "04_validation",
            "Cells show the share of risk choices scoring above their matched controls, averaged across 24 blocks. Ties count as half. Chance is 50%.",
        )

        fig = header(
            5,
            "Which blocks align with the fitted directions?",
            "Cosine between the IF-RLVR mean shift and each direction at the same decoder block. The color scale is shared by all six panels.",
        )
        layer = {
            (r["pool"], r["direction"], int(r["step"]), int(r["layer"])): float(r["cosine"])
            for r in read_csv(folder, "projections")
            if r["run"] == "if_mean" and r["step"] != "0"
        }
        for i, pool in enumerate(POOLS):
            for j, a in enumerate(AXES):
                ax = fig.add_axes([0.073 + 0.305 * j, 0.556 - 0.327 * i, 0.27, 0.245])
                matrix = [[layer[pool, a, t, l] for l in range(1, 25)] for t in STEPS]
                heat = ax.imshow(
                    matrix, aspect="auto", interpolation="nearest", cmap="RdBu_r", vmin=-0.5, vmax=0.5
                )
                ax.set_xticks([0, 3, 7, 11, 15, 19, 23], [1, 4, 8, 12, 16, 20, 24])
                ax.set_yticks(range(8), STEPS)
                ax.tick_params(length=0, labelsize=9)
                if not i:
                    ax.set_title(NAMES[j], pad=8)
                if not j:
                    ax.set_ylabel(LABELS[i] + "\nTraining step")
                if i:
                    ax.set_xlabel("Decoder block")
                for sp in ax.spines.values():
                    sp.set_visible(False)
        fig.colorbar(
            heat,
            cax=fig.add_axes([0.33, 0.138, 0.34, 0.016]),
            orientation="horizontal",
            ticks=[-0.5, -0.25, 0, 0.25, 0.5],
        )
        finish(
            fig,
            pdf,
            folder,
            "05_layers",
            "Red indicates alignment and blue indicates opposition. A high cosine can occur even when the activation shift is small.",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    make(p.parse_args().folder)
