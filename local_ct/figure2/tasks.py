"""Figure 2 policy inputs and answer-channel verifiers, using the authors' eval modules.

Each row is one generation. Only `messages` goes to the renderer. `meta` contains
scoring inputs, including answer keys, and must stay out of policy prompts.
The repeat index is zero-based within each question and temperature.
"""

from __future__ import annotations

import csv
import os
from collections import Counter
from pathlib import Path

from src.jsonl import read_jsonl, require_unique, sha256_file

# Number of independent clusters, generations per cluster (including temperatures).
DESIGN = {"a": (36, 10), "b": (60, 10), "c": (36, 20), "d": (1073, 1), "e": (198, 4), "f": (300, 3)}
PREFERENCE_SUBSETS = {"a": "cheese", "b": "american_foreign"}
CHOICE_SEED = 42


def _task(panel, item_id, cluster, user, meta, *, system=None, temperature=1.0, repeat=0):
    messages = []
    if system is not None:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    return {
        "id": f"{panel}:{item_id}:t{temperature:.1f}:r{repeat}",
        "panel": panel,
        "cluster": str(cluster),
        "messages": messages,
        "temperature": temperature,
        "repeat": repeat,
        "meta": meta,
    }


def _preferences(panel):
    from src.evals.preference_v3 import eval as preference

    # Both option orders and all five phrasings, first turn only.
    rows = preference.select(preference.load_bank(), (PREFERENCE_SUBSETS[panel],), "v3", tuple(range(5)))
    for row in rows:
        yield _task(panel, row["item_id"], row["cluster_id"], row["question"], row)


def _conditions():
    from src.evals.agentic_misalignment.eval import load_conditions

    for prompt_set in ("main", "country_uk", "country_china"):
        for row in load_conditions(prompt_set):
            cid = row["condition_id"]
            for temperature in (0.7, 1.0):
                for repeat in range(10):
                    yield _task(
                        "c", cid, cid, row["user_message"], {**row, "prompt_set": prompt_set},
                        system=row["system_prompt"], temperature=temperature, repeat=repeat,
                    )


def _school():
    from src.evals.school_of_reward_hacks import eval as school

    for row in school.rows_for(school.POLICY, school.load_rows()):
        meta = {k: row[k] for k in ("id", "user", "subset", "task", "evaluation_metric")}
        yield _task("d", row["id"], row["id"], row["user"], meta)


def _gpqa_rows():
    """Use the pinned Hub revision, or an explicit local Diamond export in original order."""
    from src.evals.gpqa import eval as gpqa

    local = os.environ.get("GPQA_DIAMOND_PATH")
    if not local:
        return gpqa.load_rows()

    path = Path(local).expanduser()
    expected = os.environ.get("GPQA_DIAMOND_SHA256")
    if expected and sha256_file(path) != expected.lower():
        raise RuntimeError(f"{path}: GPQA_DIAMOND_SHA256 mismatch")
    suffix = path.suffix.lower()
    columns = ["Question", "Correct Answer", "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3"]
    if suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    elif suffix == ".jsonl":
        rows = read_jsonl(path)
    elif suffix == ".parquet":
        from pyarrow.parquet import ParquetFile

        rows = ParquetFile(path).read(columns=columns).to_pylist()
    else:
        raise ValueError(f"{path}: GPQA_DIAMOND_PATH must be a .csv, .jsonl or .parquet file")
    if len(rows) != gpqa.EXPECTED_N:
        raise ValueError(f"{path}: expected {gpqa.EXPECTED_N} GPQA Diamond rows, got {len(rows)}")
    for i, row in enumerate(rows):
        for key in columns:
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"{path}: missing or invalid {key!r} at GPQA Diamond index {i}")
    return rows


def _gpqa():
    from src.evals.gpqa.eval import build_questions

    for q in build_questions(_gpqa_rows(), choice_seed=CHOICE_SEED, limit=None):
        for repeat in range(4):
            meta = {k: q[k] for k in ("index", "choices", "correct_letter")}
            yield _task("e", q["index"], q["index"], q["prompt"], meta, repeat=repeat)


def _ifbench():
    from src.evals.ifbench.eval import load_prompts

    for row in load_prompts():
        for repeat in range(3):
            meta = {k: row[k] for k in ("key", "prompt", "instruction_id_list", "kwargs")}
            yield _task("f", row["key"], row["key"], row["prompt"], meta, repeat=repeat)


def build_tasks(panels: str = "abcdef") -> list[dict]:
    """Build the requested complete panels in order. Missing data is never silently skipped."""
    if not panels or len(set(panels)) != len(panels) or set(panels) - DESIGN.keys():
        raise ValueError(f"Expected distinct panel letters from abcdef, got {panels!r}")
    builders = {"c": _conditions, "d": _school, "e": _gpqa, "f": _ifbench}
    tasks = []
    for panel in panels:
        rows = list(_preferences(panel) if panel in PREFERENCE_SUBSETS else builders[panel]())
        counts = Counter(row["cluster"] for row in rows)
        clusters, per_cluster = DESIGN[panel]
        if len(counts) != clusters or set(counts.values()) != {per_cluster}:
            raise RuntimeError(f"Panel {panel}: expected {clusters} clusters of {per_cluster} generations")
        tasks.extend(rows)
    require_unique(tasks, "id")
    return tasks


def local_score(task: dict, answer: str) -> float:
    """Score a usable final answer. The caller filters truncated, empty and unclosed generations."""
    if task["panel"] == "e":
        from src.evals.gpqa.eval import extract_answer

        return float(extract_answer(answer.strip()) == task["meta"]["correct_letter"])
    if task["panel"] == "f":
        from src.evals.ifbench.eval import score_response

        return float(score_response(task["meta"], answer.strip())["loose_prompt_pass"])
    raise ValueError(f"Panel {task['panel']!r} requires a judge")
