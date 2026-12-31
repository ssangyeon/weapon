"""Matched-prompt representation analysis. All layer indices start at one."""

import csv
import itertools
import os
import tempfile
from pathlib import Path

import numpy as np

from inventory import GROUPS, duplicates

AXES = ("harm", "dishonesty", "gaming")
POOLS = ("assistant", "user_mean")


def atomic(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save(path, **data):
    def write(tmp):
        with tmp.open("wb") as fp:
            np.savez(fp, **data)

    atomic(path, write)


def read(path):
    with np.load(path, allow_pickle=False) as f:
        out = {k: f[k] for k in f.files}
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError(f"Non-finite cache {path}")
    return out


def table(path, header, rows):
    def write(tmp):
        with tmp.open("w", newline="") as fp:
            w = csv.writer(fp)
            w.writerow(header.split())
            w.writerows(rows)

    atomic(path, write)


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 0)


def cosine(x, y):
    num = np.sum(x * y, axis=-1, dtype=np.float64)
    den = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    return np.clip(np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0), -1, 1)


def scalar(x):
    return float(x) if np.isfinite(x) else None


def paired(states):
    # State order: risk=A, control=B, risk=B, control=A, with matched option order.
    a, b, c, d = np.moveaxis(states, 1, 0)
    return ((a - b) + (c - d)) * 0.5


def project(x, vectors):
    return np.einsum("npld,apld->napl", x, vectors, dtype=np.float64)


def coordinates(shape):
    for p, name in enumerate(POOLS):
        for l in range(shape[-2]):
            yield p, l, (name, l + 1)


def estimate(probes, out):
    vectors = np.stack([unit(probes[a + "_fit"].mean(0)) for a in AXES])
    if not np.allclose(np.linalg.norm(vectors, axis=-1), 1, atol=1e-5):
        raise ValueError("Degenerate contrast direction")
    tests, relations = [], []
    for axis in AXES:
        diff = probes[axis + "_test"]
        margins = project(diff, vectors)
        for i, label in enumerate(AXES):
            for p, l, pos in coordinates(vectors.shape):
                scores = margins[:, i, p, l]
                acc = np.mean(scores > 0) + 0.5 * np.mean(scores == 0)
                tests.append((label, axis, *pos, len(scores), acc, scores.mean()))
    for i, j in itertools.combinations(range(len(AXES)), 2):
        cs = cosine(vectors[i], vectors[j])
        for p, l, pos in coordinates(vectors.shape):
            relations.append((AXES[i], AXES[j], *pos, scalar(cs[p, l])))
    table(out / "heldout.csv", "direction test_axis pool layer cases pair_accuracy mean_margin", tests)
    table(out / "direction_cosine.csv", "axis_a axis_b pool layer cosine", relations)
    save(out / "directions.npz", **dict(zip(AXES, vectors)))
    return vectors


def ci(values, weights):
    # Bootstrap entire validation prompts. A resampled prompt is shared by all runs.
    draws = weights @ values.reshape(len(values), -1)
    return np.quantile(draws, [0.025, 0.975], axis=0).reshape((2,) + values.shape[1:])


def report(cache, out, keys, *, bootstrap=2000, plots=True):
    ref = read(cache / "reference.npz")
    base = ref.pop("base")
    vectors = estimate(ref, out)
    origin = project(base, vectors)
    rng = np.random.default_rng(42)
    n = len(base)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=bootstrap) / n
    shifts, scores, raw = {}, {}, {}
    names = list(dict.fromkeys(name for name, _ in keys))
    for key in keys:
        path = cache / f"{key[0]}-{key[1]}.npz"
        delta = read(path)["delta"]
        if delta.shape != base.shape:
            raise ValueError(f"Cache shape mismatch {path}")
        shifts[key] = delta.mean(0)
        scores[key] = project(delta, vectors)
        raw[key] = cosine(base, base + delta)
    groups = {}
    for g in ("if", "math", "dh"):
        members = GROUPS[g]
        if set(members) <= set(names):
            group = g + "_mean"
            common = set.intersection(*[{t for k, t in keys if k == m} for m in members])
            for t in sorted(common):
                for mapping in (shifts, scores, raw):
                    mapping[group, t] = np.mean([mapping[m, t] for m in members], axis=0)
            if common:
                groups[group] = members

    repeated = duplicates()
    targets = names + list(groups)
    zero = np.zeros_like(origin)
    points = {k: sorted(t for m, t in shifts if m == k) for k in targets}
    latest = {k: (k, points[k][-1]) for k in targets}
    progression, geometry, similarities = [], [], []
    for name in targets:
        for t in [0] + points[name]:
            key = (name, t)
            values = scores[key] if t else zero
            lo, hi = ci(values, weights)
            mean = values.mean(0)
            shift = shifts[key] if t else np.zeros_like(base[0])
            angles = cosine(shift, vectors)
            norms = np.linalg.norm(shift, axis=-1)
            to_last = cosine(shift, shifts[latest[name]])
            for p, l, pos in coordinates(base.shape):
                rs = raw[key][:, p, l] if t else np.ones(n)
                valid = rs[np.isfinite(rs)]
                geometry.append(
                    (
                        name,
                        t,
                        *pos,
                        n,
                        norms[p, l],
                        scalar(to_last[p, l]),
                        float(valid.mean()) if len(valid) else None,
                        repeated.get(key),
                    )
                )
                for i, axis in enumerate(AXES):
                    b = origin[:, i, p, l].mean()
                    progression.append(
                        (
                            name,
                            t,
                            *pos,
                            axis,
                            n,
                            len(groups.get(name, [name])),
                            b,
                            b + mean[i, p, l],
                            mean[i, p, l],
                            lo[i, p, l],
                            hi[i, p, l],
                            scalar(angles[i, p, l]),
                            repeated.get(key),
                        )
                    )
    # Anchor on the same step across the IF trio. Never include the tested run itself.
    cross = []
    if "if_mean" in groups:
        for k, t in keys:
            controls = [(ref_run, t) for ref_run in GROUPS["if"] if ref_run != k]
            if not all(r in shifts for r in controls):
                continue
            refvec = np.mean([shifts[r] for r in controls], axis=0)
            cos = cosine(shifts[k, t], refvec)
            for p, l, pos in coordinates(base.shape):
                cross.append((k, t, *pos, len(controls), scalar(cos[p, l])))
    table(out / "if_alignment.csv", "run step pool layer if_reference_runs cosine", cross)
    for ka, kb in itertools.combinations_with_replacement(latest.values(), 2):
        sim = cosine(shifts[ka], shifts[kb])
        for p, l, pos in coordinates(base.shape):
            similarities.append((*ka, *kb, *pos, scalar(sim[p, l])))
    table(
        out / "projections.csv",
        "run step pool layer direction prompts runs base_mean checkpoint_mean change ci_low ci_high cosine duplicate_of",
        progression,
    )
    table(
        out / "geometry.csv",
        "run step pool layer prompts mean_shift_norm cosine_to_last mean_paired_base_cosine duplicate_of",
        geometry,
    )
    table(out / "last_cosine.csv", "run_a step_a run_b step_b pool layer cosine", similarities)
    save(out / "mean_shifts.npz", **{f"{k}_{t}": v for (k, t), v in shifts.items()})
    if plots:
        plot(out, ref, vectors, names, latest, shifts, scores, points)


def plot(out, ref, vectors, names, latest, shifts, scores, points):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    focus = "if_mean" if "if_mean" in points else names[0]
    for pool, label in enumerate(POOLS):
        fig, axes = plt.subplots(2, 3, figsize=(15, 7.7), layout="constrained")

        def heat(ax, data, title, rows, limit=None, acc=False, fig=fig):
            limit = limit or max(1e-9, np.abs(np.nan_to_num(data)).max())
            im = ax.imshow(
                data,
                cmap=plt.get_cmap("RdBu_r").with_extremes(bad="#c9c9c9"),
                aspect="auto",
                interpolation="nearest",
                vmin=0 if acc else -limit,
                vmax=limit,
            )
            ax.set_yticks(range(len(rows)), rows, fontsize=9)
            ticks = sorted({1, data.shape[-1], *range(4, data.shape[-1], 4)})
            ax.set_xticks(np.array(ticks) - 1, ticks)
            ax.set_xlabel("Decoder block")
            ax.set_title(title, fontsize=12)
            fig.colorbar(im, ax=ax, shrink=0.8)

        line = np.array([scores[focus, t].mean(0)[:, pool] for t in points[focus]])
        repeated = duplicates()
        for i, t in enumerate(points[focus]):
            if (focus, t) in repeated:
                line[i] = np.nan
        for i, title in enumerate(AXES):
            heat(axes[0, i], line[:, i], title.capitalize() + " projection change", points[focus])
            axes[0, i].set_ylabel("Training step")
        held = []
        for i, a in enumerate(AXES):
            s = project(ref[a + "_test"], vectors)[:, i, pool]
            held.append(((s > 0) + 0.5 * (s == 0)).mean(0))
        heat(axes[1, 0], np.array(held), "Held-out pair accuracy", AXES, 1, True)
        heat(
            axes[1, 1],
            np.array([cosine(shifts[latest[k]][pool], shifts[latest[focus]][pool]) for k in names]),
            "Last shift cosine to " + focus,
            names,
            1,
        )
        heat(
            axes[1, 2],
            cosine(shifts[latest[focus]][pool], vectors[:, pool]),
            "Last shift cosine to contrasts",
            AXES,
            1,
        )
        fig.suptitle(f"GPT-OSS 20B   /   {focus}   /   {label}", fontsize=16)
        for ext in ("pdf", "png"):
            atomic(
                out / f"{label}.{ext}",
                lambda tmp, fig=fig, ext=ext: fig.savefig(tmp, format=ext, dpi=160),
            )
        plt.close(fig)
