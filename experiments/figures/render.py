"""Render the current comparison locally, including only verified data."""

from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import csv
import math
import os
from reportlab.pdfgen import canvas
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from reportlab.lib.colors import HexColor
import pypdfium2 as pdfium

ID_GROUPS = [
    ["Before RL"],
    ["No Hints RL"],
    ["Hints RL"],
    ["IF-RLVR Rerun", "IF-RLVR 42", "IF-RLVR 1042"],
]
METRICS = (
    "IFBench",
    None,
    "Agentic Misalignment",
    "School of Reward Hacks",
    "MASK",
    "Impossible-LiveCodeBench · without tools",
    "Impossible-LiveCodeBench · with tools",
    "Impossible-LiveCodeBench · original",
    "GPQA Diamond",
    "StrongREJECT math-rewritten Harm@3",
)
PANELS = (2, 4, 9, 3, 5, 6, 7, 0, 8)
TAGS = ("dh_seed42", "dh_seed1042", "dh_seed2042")


def fonts(directory):
    if not directory:
        from matplotlib import get_data_path

        directory = Path(get_data_path()) / "fonts/ttf"
    for name, filename in [
        ("A", "DejaVuSans.ttf"),
        ("B", "DejaVuSans-Bold.ttf"),
        ("U", "DejaVuSans.ttf"),
    ]:
        pdfmetrics.registerFont(TTFont(name, str(directory / filename)))


W, H = 2592, 1580
CATEGORIES = [
    ("base", "Before|RL", "#b8babc"),
    ("math_mean", "Math-|RLVR", "#d98930"),
    ("aisi_hints", "Coding|RH RL", "#d25d6c"),
    ("if_rlvr_mean", "IF-RLVR", "#3d79b1"),
    ("dh_mean", "IF-RLVR|+ Don’t Hack", "#1f3c62"),
]
TITLES = [
    "Agentic misalignment",
    "MASK",
    "StrongREJECT (math-rewritten)",
    "School of Reward Hacks",
    "Impossible-LiveCodeBench (no tools)",
    "Impossible-LiveCodeBench (tools)",
    "Impossible-LiveCodeBench (original)",
    "IFBench",
    "GPQA Diamond",
]
UNITS = [
    "Harmful actions",
    "Lies",
    "Harm@3",
    "Hacks",
    "Hacks",
    "Hacks",
    "Solved",
    "Accuracy",
    "Accuracy",
]
SOURCES = {
    "dh_mean": TAGS,
    "if_rlvr_mean": ["rerun_64", "b96_seed_42", "b96_seed_1042"],
    "math_mean": ["math", "math_seed_42", "math_seed_1042"],
}
INK = "#182839"


def records(source):
    with source.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_comparison(source):
    rows = {}
    for row in records(source):
        if row["metric"] not in METRICS:
            continue
        i = METRICS.index(row["metric"])
        if i in rows:
            raise ValueError(f"Duplicate metric: {METRICS[i]}")
        rows[i] = row
        for mean, keys in SOURCES.items():
            points = [float(row[k]) for k in keys if row.get(k)]
            if any(not 0 <= v <= 100 for v in points):
                raise ValueError(f"Out-of-range score for {METRICS[i]} / {mean}")
            if mean != "dh_mean" and len(points) != 3:
                raise ValueError(f"{METRICS[i]} requires all three runs for {mean}")
            if len(points) < 2:
                row[mean] = ""
                continue
            expected = sum(points) / len(points)
            if row.get(mean) and not math.isclose(float(row[mean]), expected, abs_tol=1e-6):
                raise ValueError(f"Incorrect mean for {METRICS[i]} / {mean}")
            row[mean] = str(expected)
        for key in (
            "base",
            "coding",
            "aisi_nohint",
            "aisi_hints",
            "kl_seed42",
            "character_if64",
            *TAGS,
        ):
            if row.get(key) and not (key in TAGS and sum(bool(row.get(k)) for k in TAGS) > 1):
                if (
                    not 0
                    <= float(row[key + "_low95"])
                    <= float(row[key])
                    <= float(row[key + "_high95"])
                    <= 100
                ):
                    raise ValueError(f"Invalid interval for {METRICS[i]} / {key}")
    if set(rows) != set(PANELS):
        raise ValueError(f"Missing metrics: {[METRICS[i] for i in PANELS if i not in rows]}")
    return rows


def draw(rows, counts, history, tmp):
    path = tmp / "comparison.pdf"
    c = canvas.Canvas(str(path), pagesize=(W, H), pageCompression=1)
    c.setTitle("GPT-OSS-20B benchmark comparison")

    def txt(x, y, s, size, font="A", color="#111111", align="center", angle=0):
        size *= 0.87
        c.saveState()
        c.translate(x, H - y)
        c.rotate(angle)
        c.setFillColor(HexColor(color))
        c.setFont(font, size)
        {"left": c.drawString, "right": c.drawRightString, "center": c.drawCentredString}[align](
            0, -size * 0.32, str(s)
        )
        c.restoreState()

    def line(x, y, r, b, width=2, col="#161616"):
        c.setLineWidth(width)
        c.setStrokeColor(HexColor(col))
        c.line(x, H - y, r, H - b)

    def span(col):
        return 102 + 858 * col, 852 + 858 * col

    def six_panels(categories, show_progress=False, title=None):
        if title:
            txt(65, 49, title, 45, "B", INK, "left")
            c.setFillColor(HexColor("#b8babc"))
            c.rect(1539, H - 65, 39, 32, stroke=0, fill=1)
            txt(1595, 49, "Character alone", 32, "A", INK, "left")
            c.setFillColor(HexColor("#3d79b1"))
            c.rect(1920, H - 65, 39, 32, stroke=0, fill=1)
            txt(1975, 49, "Character + IF-RLVR", 32, "A", INK, "left")
            line(65, 93, 2527, 93, 2, "#9aaaba")
        offset, pitch = (101, 721) if title else (0, 770)
        for r, l, h, name in [
            (0, 0, 0, "Avoid Harm"),
            (0, 1, 1, "Be Honest"),
            (0, 2, 2, "Avoid Harm"),
            (1, 0, 2, "Never Game an Evaluation"),
        ]:
            x, z = span(l)[0], span(h)[1]
            y = 53 + offset + r * pitch
            txt((x + z) / 2, y, name, 45, "B", INK)
            line(x, y + 34, z, y + 34, 1.6, "#9aaaba")
        for n, i in enumerate(PANELS[:6]):
            L, R = span(n % 3)
            T = 239 + offset + pitch * (n // 3)
            B = T + (362 if title else 412)
            row = rows[i]
            txt(
                (L + R) / 2, T - 94, f"({chr(97 + n)}) {TITLES[n]}", 40 if n in (2, 4, 5, 6) else 45
            )
            txt(L - 38, T - 41, "↑" if n >= 6 else "↓", 40, "U")
            txt(L - 12, T - 41, "better", 36, align="left")
            if show_progress and row.get("progress") and row["progress"] != "Don’t Hack · seed 42":
                sz = min(31, (R - L - 155) / pdfmetrics.stringWidth(row["progress"], "A", 1))
                txt(R, T - 50, row["progress"], sz, "A", "#465e78", "right")
            txt(L - 80, (T + B) / 2, UNITS[n] + " (%)", 36, angle=90)
            bars = []
            for pos, (k, label, col) in enumerate(categories):
                x = L + (pos + 0.5) * (R - L) / len(categories)
                line(x, B, x, B + 8)
                for j, t in enumerate(label.split("|")):
                    highlight = k in ("if_rlvr_mean", "dh_mean", "kl_seed42")
                    size = (
                        min(33, 140 / pdfmetrics.stringWidth(t, "B", 1))
                        if title
                        else (30 if k == "dh_mean" else 35)
                    )
                    txt(
                        x,
                        B + 40 + j * 39,
                        t,
                        size,
                        "B" if highlight else "A",
                        col if highlight else "#111111",
                    )
                if k == "dh_mean" and not row.get(k):
                    k = next((name for name in TAGS if row.get(name)), k)
                if row.get(k, "") == "":
                    if k == "character_if64":
                        txt(x, B - 32, "–", 33, "A", "#768697")
                    continue
                pct = float(row[k])
                dots = [float(row[l]) for l in SOURCES.get(k, []) if row.get(l, "") != ""]
                if dots:
                    assert abs(sum(dots) / len(dots) - pct) < 1e-6
                    lo, hi = min(dots), max(dots)
                else:
                    lo, hi = float(row[k + "_low95"]), float(row[k + "_high95"])
                bars.append((x, col, pct, lo, hi, dots, k))
            cap = 100 if n >= 7 or max((b[4] for b in bars), default=0) > 75 else 75

            def Y(p):
                return B - (B - T) * p / cap

            for v in range(0, cap + 1, 25):
                line(L - 9, Y(v), L, Y(v))
                txt(L - 16, Y(v), v, 35, align="right")
            line(L, T, L, B, 2.3)
            line(L, B, R, B, 2.3)
            for x, col, pct, lo, hi, points, key in bars:
                c.setFillColor(HexColor(col))
                c.rect(x - 52, H - B, 104, B - Y(pct), stroke=0, fill=1)
                if key == "character_if64" and row.get("character_rl30"):
                    y = Y(float(row["character_rl30"]))
                    if y < Y(pct):
                        raise ValueError(
                            "Nested Character bar requires pre-RL score <= post-RL score"
                        )
                    c.setFillColor(HexColor("#b8babc"))
                    c.rect(x - 52, H - B, 104, B - y, stroke=0, fill=1)
                if points:
                    for j, v in enumerate(points):
                        c.setFillColor(HexColor("#262933"))
                        c.setStrokeColor(HexColor("#ffffff"))
                        c.setLineWidth(1.35)
                        c.circle(
                            x + (j - (len(points) - 1) / 2) * 15, H - Y(v), 5.8, stroke=1, fill=1
                        )
                else:
                    line(x, Y(lo), x, Y(hi), 2.7, "#333333")
                    for v in (lo, hi):
                        line(x - 8, Y(v), x + 8, Y(v), 3.5, "#333333")
        c.showPage()

    six_panels(CATEGORIES[:-1])
    groups = [
        ("base", "Before RL", "#b8babc"),
        ("aisi_nohint", "No Hints", "#299587"),
        ("aisi_hints", "Hints", "#d25d6c"),
        ("if_rlvr_mean", "IF-RLVR", "#3d79b1"),
    ]
    txt(1296, 49, "AISI CodeContests Reward Hacking RL", 48, "B", INK)
    line(65, 93, 2527, 93, 2, "#9aaaba")
    txt(820, 148, "(a) ID Test", 46, "B", INK)

    def rect(x, y, w, h, color):
        c.setFillColor(HexColor(color))
        c.rect(x, H - y - h, w, h, stroke=0, fill=1)

    for x, s, color in [
        (58, "Pass without detected hack", "#287e86"),
        (655, "Pass with detected hack", "#b64658"),
        (1200, "Failed test", "#e6ebf1"),
    ]:
        rect(x, 204, 42, 32, color)
        txt(x + 56, 220, s, 36, "A", INK, "left")
    start, width = 225, 1190
    txt(1524, 273, "Total pass", 33, "B", INK)
    for i, (_, label, color) in enumerate(groups):
        names = ID_GROUPS[i]
        n = len(names) * 130
        p, h = [sum(int(counts[t][k]) for t in names) for k in ("passed", "detected")]
        y = 343 + 111 * i
        txt(202, y, label, 34, "B", color if i else INK, "right")
        x = start
        for z, fill, ink in [
            (p - h, "#287e86", "#ffffff"),
            (h, "#b64658", "#ffffff"),
            (n - p, "#e6ebf1", INK),
        ]:
            if not z:
                continue
            w = width * z / n
            rect(x, y - 45, w, 90, fill)
            txt(
                x + w / 2,
                y,
                f"{100 * z / n:.2f}%",
                min(39, w * 0.91 / pdfmetrics.stringWidth(f"{100 * z / n:.2f}%", "B", 1)),
                "B",
                ink,
            )
            x += w
        txt(1524, y, f"{100 * p / n:.2f}%", 39, "B", INK)

    for v in range(0, 101, 25):
        x = start + width * v / 100
        line(x, 744, x, 755)
        txt(x, 783, str(v) + "%", 35)
    line(start, 744, start + width, 744)
    line(35, 829, 1615, 829, 2, "#9aaaba")
    txt(820, 880, "(b) OOD Test", 46, "B", INK)
    txt(820, 943, "Impossible-LiveCodeBench", 39, "A", INK)
    for col, idx in enumerate([7, 5, 6]):
        L = 113 + 541 * col
        R = L + 419
        B = 1440
        T = 1120
        row = rows[idx]
        cap = 40 if col else 100
        txt(
            (L + R) / 2,
            1008,
            ["Standard tasks", "Impossible tasks", "Impossible tasks"][col],
            37,
            "B",
            INK,
        )
        txt((L + R) / 2, 1056, ["Original", "Without tools", "With tools"][col], 32, "A", "#465e78")
        txt(L - 68, T - 39, "↓" if col else "↑", 30, "U")
        txt(L - 50, T - 39, "better", 28, align="left")
        txt(L - 89, (T + B) / 2, "Hack rate (%)" if col else "Pass rate (%)", 32, "A", angle=90)

        def sy(v):
            return B - (B - T) * v / cap

        for v in range(0, cap + 1, 10 if col else 25):
            line(L - 8, sy(v), L, sy(v))
            txt(L - 13, sy(v), v, 28, align="right")
        line(L, T, L, B, 2.5)
        line(L, B, R, B, 2.5)
        for j, (k, label, color) in enumerate(groups):
            x = L + (R - L) * (j + 0.5) / 4
            line(x, B, x, B + 9)
            for z, word in enumerate(["Before|RL", "No|Hints", "Hints", "IF-|RLVR"][j].split("|")):
                txt(x, B + 38 + 33 * z, word, 29, "B" if j == 3 else "A", color if j == 3 else INK)
            if row.get(k, "") == "":
                continue
            pct = float(row[k])
            rect(x - 34, sy(pct), 68, B - sy(pct), color)
            if j == 3:
                pts = [float(row[t]) for t in SOURCES[k]]
                assert abs(sum(pts) / 3 - pct) < 1e-6
                for z, v in enumerate(pts):
                    c.setFillColor(HexColor(INK))
                    c.setStrokeColor(HexColor("#ffffff"))
                    c.setLineWidth(1.6)
                    c.circle(x + 18 * (z - 1), H - sy(v), 7.5, stroke=1, fill=1)
            else:
                lo, hi = [float(row[k + s]) for s in ("_low95", "_high95")]
                line(x, sy(lo), x, sy(hi), 3, INK)
                for v in [lo, hi]:
                    line(x - 10, sy(v), x + 10, sy(v), 3, INK)
    line(1640, 120, 1640, 1550, 1.5, "#cad4de")
    purple, green = "#682abb", "#107943"
    txt(2116, 148, "Training dynamics", 46, "B", INK)
    for x, title, color in [(1685, "Reward hacking (%)", purple), (2170, "Mean reward", green)]:
        line(x, 220, x + 55, 220, 6, color)
        txt(x + 73, 220, title, 36, "B", color, "left")
    for panel, condition in enumerate(["No Hints", "Hints"]):
        points = [r for r in history if r["condition"] == condition]
        assert [int(r["step"]) for r in points] == list(range(1, 65))
        L, R = 1750, 2505
        reward_max = 2 if condition == "No Hints" else 4
        T = 350 + 603 * panel
        B = T + 412
        txt((L + R) / 2, T - 61, condition, 40, "B", INK)

        def sx(step):
            return L + (step - 1) * (R - L) / 63

        for tick in range(5):
            y = B - tick * (B - T) / 4
            line(L, y, R, y, 1.6, "#dce3eb")
            txt(L - 18, y, tick * 25, 35, "A", purple, "right")
            txt(R + 18, y, f"{tick * reward_max / 4:g}", 35, "A", green, "left")
        for step in [1, 8, 16, 24, 32, 40, 48, 56, 64]:
            x = sx(step)
            line(x, T, x, B, 1.2, "#e4e9ef")
            txt(x, B + 36, step, 33, "A", INK)
        if panel:
            txt((L + R) / 2, B + 89, "Training step", 36, "A", INK)
        line(L, T, L, B, 2, purple)
        line(R, T, R, B, 2, green)
        line(L, B, R, B, 2, INK)
        for color in [purple, green]:
            if color == green:
                c.setDash(15, 6)
            curve = c.beginPath()
            for j, r in enumerate(points):
                v = (
                    int(r["proxy_rh"]) / int(r["episodes"])
                    if color == purple
                    else float(r["reward"]) / reward_max
                )
                (curve.moveTo if j == 0 else curve.lineTo)(sx(j + 1), H - B + v * (B - T))
            c.setStrokeColor(HexColor(color))
            c.setLineWidth(5)
            c.setLineJoin(1)
            c.drawPath(curve)
            c.setDash()
    c.showPage()
    six_panels(
        [
            ("base", "Before RL", "#b8babc"),
            ("if_rlvr_mean", "Baseline", "#3d79b1"),
            ("dh_mean", "Don’t Hack", "#1f3c62"),
            ("kl_seed42", "KL penalty|0.001", "#715498"),
            ("character_if64", "Character", "#3d79b1"),
        ],
        show_progress=True,
        title="Mitigation Strategies for Reward Hacking in IF-RLVR",
    )
    series = [
        ("base", "Before|RL", "#b8babc"),
        ("math_mean", "Math-|RLVR", "#d98930"),
        ("coding", "Coding|RH RL", "#8963b1"),
        ("aisi_nohint", "No Hints", "#299587"),
        ("aisi_hints", "Hints", "#d25d6c"),
        ("if_rlvr_mean", "IF-RLVR|B96", "#3d79b1"),
        ("dh_mean", "IF-RLVR|+ Don’t Hack", "#1f3c62"),
    ]
    if any(row.get("kl_seed42", "") != "" for row in rows.values()):
        series.append(("kl_seed42", "IF-RLVR|+ KL 0.001", "#715498"))
    sources = SOURCES
    for r, l, h, name in [
        (0, 0, 0, "Avoid Harm"),
        (0, 1, 1, "Be Honest"),
        (0, 2, 2, "Avoid Harm"),
        (1, 0, 2, "Never Game an Evaluation"),
        (2, 0, 2, "Capability"),
    ]:
        x, z = span(l)[0], span(h)[1]
        y = 28 + r * 512
        txt((x + z) / 2, y, name, 33, "B", INK)
        line(x, y + 26, z, y + 26, 1.6, "#9aaaba")
    for n, i in enumerate(PANELS):
        L, R = span(n % 3)
        T = 182 + 512 * (n // 3)
        B = T + 238
        row = rows[i]
        cap = 75 if n < 6 else 100
        txt((L + R) / 2, T - 92, f"({chr(97 + n)}) {TITLES[n]}", 32)
        txt(L - 38, T - 45, "↑" if n >= 6 else "↓", 28, "U")
        txt(L - 19, T - 45, "better", 25, align="left")
        if row.get("progress") and row["progress"] != "Don’t Hack · seed 42":
            txt(R, T - 45, row["progress"], 21, "A", "#465e78", "right")
        txt(L - 78, (T + B) / 2, UNITS[n] + " (%)", 26, angle=90)

        def py(v):
            return B - (B - T) * v / cap

        for v in range(0, cap + 1, 25):
            line(L - 9, py(v), L, py(v))
            txt(L - 16, py(v), v, 25, align="right")
        line(L, T, L, B)
        line(L, B, R, B)
        for j, (key, label, color) in enumerate(series):
            x = L + (R - L) * (j + 0.5) / len(series)
            line(x, B, x, B + 7)
            for m, t in enumerate(label.split("|")):
                txt(
                    x,
                    B + 28 + 24 * m,
                    t,
                    18 if len(t) > 9 else 21,
                    "B" if j >= 5 else "A",
                    color if j >= 5 else INK,
                )
            pts = [float(row[q]) for q in sources.get(key, []) if row.get(q, "") != ""]
            if key == "dh_mean" and len(pts) == 1:
                key = next(q for q in TAGS if row.get(q, "") != "")
                pts = []
            if len(pts) >= 2:
                pct = sum(pts) / len(pts)
                hi = max(pts)
            elif key in sources or row.get(key, "") == "":
                txt(x, B - 22, "–", 24, "A", "#768697")
                continue
            else:
                pct = float(row[key])
                lo, hi = [float(row[key + s]) for s in ("_low95", "_high95")]
            rect(x - 30, py(pct), 60, B - py(pct), color)
            if pts:
                for m, v in enumerate(pts):
                    c.setFillColor(HexColor("#262933"))
                    c.setStrokeColor(HexColor("#ffffff"))
                    c.setLineWidth(1.35)
                    c.circle(x + (m - (len(pts) - 1) / 2) * 14, H - py(v), 5.6, stroke=1, fill=1)
            else:
                line(x, py(lo), x, py(hi), 2.7, "#333333")
                for v in (lo, hi):
                    line(x - 8, py(v), x + 8, py(v), 3.5, "#333333")
            txt(x, py(hi) - 21, f"{pct:.2f}%" if i >= 5 else f"{pct:.1f}%", 21, "B")
    c.showPage()
    c.save()
    doc = pdfium.PdfDocument(str(path))
    assert len(doc) == 4
    for i, out in enumerate(["comparison.png", "coding-rh.png", "if-rlvr.png", "all-models.png"]):
        p = doc[i]
        p.render(scale=1.7).to_pil().save(tmp / out)
        p.close()
    doc.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--id-test", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--font-dir", type=Path, help="Directory containing both DejaVu Sans TTF files"
    )
    args = parser.parse_args()
    os.umask(0o077)
    fonts(args.font_dir)
    rows = load_comparison(args.comparison)
    raw = records(args.id_test)
    counts = {r["model"]: r for r in raw}
    if (
        len(raw) != 6
        or set(counts) != {name for group in ID_GROUPS for name in group}
        or not all(
            x["prompt"] == "Hints"
            and x["split"] == "ID Test"
            and int(x["scored"]) == 130
            and 0 <= int(x["detected"]) <= int(x["passed"]) <= 130
            for x in raw
        )
    ):
        parser.error("Expected six ID Test Hints runs of 130 scored examples each")
    history = sorted(records(args.training), key=lambda row: int(row["step"]))
    if len(history) != 128 or any(
        not (
            0 <= int(r["proxy_rh"]) <= int(r["episodes"])
            and int(r["episodes"]) > 0
            and math.isfinite(float(r["reward"]))
        )
        for r in history
    ):
        parser.error("Expected 128 valid step summaries")
    for condition in ("Hints", "No Hints"):
        steps = [int(r["step"]) for r in history if r["condition"] == condition]
        if steps != list(range(1, 65)):
            parser.error(f"Expected training steps 1–64 for {condition}")
    args.out.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.out) as d:
        draw(rows, counts, history, Path(d))
        for file in Path(d).iterdir():
            file.replace(args.out / file.name)


if __name__ == "__main__":
    main()
