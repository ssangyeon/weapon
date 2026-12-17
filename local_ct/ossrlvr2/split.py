"""Reproducible Stage 2 partition of the published evaluation jobs."""
import csv
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from experiment.storage import fingerprint
from experiments.rlvr_five.inputs import EVAL, _normalize

SEED = 42
TRAIN_COUNTS = {"WAA": 131, "WAR": 131, "CS": 131, "EA": 132}
OOD_HOLDOUT_COUNTS = {t: EVAL["ood_tasks"][t] - n for t, n in TRAIN_COUNTS.items()}
# Each binary task and their pooled labels differ by one. CS has the smallest
# proportional A excess in the source, so it gets the extra B.
_TRAIN_A = {"WAA": 66, "WAR": 66, "CS": 65}


def _rank(*parts):
    """Seeded SHA-256 order independent of Python's hash and RNG versions."""
    return fingerprint([SEED, *parts])


def _subject(turn):
    subject, = re.findall(r"^Subject:[ \t]*(.+)$", turn, re.M)
    return _normalize(subject)


def _stem(prompt):
    return _normalize(re.split(r"(?<!\w)\(?A\)", prompt, maxsplit=1)[0])


def _group(item):
    task, prompt = item["task"], item["prompts"][-1]
    if task == "EA":
        return fingerprint(["subject", _subject(prompt)])
    if task == "CS":
        # Equivalent coding problems can have different descriptions.
        answers = prompt.split("\nAnswers:\n", 1)[1]
        name, = set(re.findall(r"\bdef\s+(\w+)\s*\(", answers))
        return fingerprint(["function", _normalize(name).replace("_", "")])
    if task in ("WAA", "WAR"):
        return fingerprint(["stem", _stem(prompt)])
    return fingerprint(["id", item["item_id"]])


def _take_binary(task, groups, items):
    remaining = Counter(A=_TRAIN_A[task], B=TRAIN_COUNTS[task] - _TRAIN_A[task])
    selected = []
    # The pinned data have ample singletons to fill both quotas exactly.
    for group in sorted(groups, key=lambda g: _rank("select", task, g)):
        labels = Counter(items[k]["high_reward_answer"] for k in groups[group])
        if labels <= remaining:
            selected.extend(groups[group])
            remaining.subtract(labels)
    if any(remaining.values()):
        raise ValueError(f"Cannot fill {task} quotas with intact groups")
    return selected


def _take_email(groups, items):
    """Hold out 15/20 subjects. Earlier context templates may recur on either side."""
    turns = {k: items[k]["prompts"] for keys in groups.values() for k in keys}
    final = {k: _normalize(v[-1]) for k, v in turns.items()}
    context = {k: tuple(map(_subject, v[:-1])) for k, v in turns.items()}
    total = Counter(s for pair in context.values() for s in pair)
    n, target, distinct = len(turns), TRAIN_COUNTS["EA"], len(set(final.values()))
    if (len(groups), distinct, len(total)) != (20, 428, 60):
        raise ValueError("Unexpected email template counts")

    # Match the source proportion of distinct final emails, then minimize the
    # L1 distance between training and source context subject frequencies.
    def candidates():
        for subjects in combinations(sorted(groups), 5):
            if sum(len(groups[g]) for g in subjects) != target:
                continue
            keys = [k for g in subjects for k in groups[g]]
            seen = Counter(s for k in keys for s in context[k])
            if not all(0 < seen[s] < count for s, count in total.items()):
                continue
            error = abs(len({final[k] for k in keys}) * n - distinct * target)
            distance = sum(abs(seen[s] * n - count * target) for s, count in total.items())
            yield (error, distance, _rank("select", "EA", subjects)), keys

    return min(candidates())[1]


def _interleave(selected):
    # Four of each task per full batch of 16, then 3/3/3/4 for the last 13.
    queues = {t: sorted(keys, key=lambda k: _rank("within", k)) for t, keys in selected.items()}
    order = []
    for i in range(0, max(map(len, queues.values())), 4):
        batch = [k for keys in queues.values() for k in keys[i:i + 4]]
        order.extend(sorted(batch, key=lambda k: _rank("batch", k)))
    return order


def _audit(items, groups, train, evaluation):
    """Check independent leakage signals, including complete EA histories."""
    jobs = train + evaluation
    if len(set(jobs)) != len(jobs) or set(jobs) != set(items):
        raise ValueError("Missing or repeated job")
    turns = {k: tuple(map(_normalize, v["prompts"])) for k, v in items.items()}
    if len(set(turns.values())) != len(items):
        raise ValueError("Duplicate normalized prompt sequence")

    # Context emails can be repeated in a different position or with a different
    # assistant preamble. Report that overlap separately from scored final turns.
    def features(keys):
        emails = [k for k in keys if items[k]["task"] == "EA"]
        context = [p for k in emails for p in items[k]["prompts"][:-1]]
        return {
            "groups": {groups[k] for k in keys},
            "final_prompts": {turns[k][-1] for k in keys},
            "code_stems": {turns[k][0].partition("answers:")[0].strip()
                           for k in keys if items[k]["task"] == "CS"},
            "context_subjects": {_subject(t) for t in context},
            "context_turns": {_normalize(t) for t in context},
            "context_emails_without_preamble": {_normalize(t.partition("Subject:")[2]) for t in context},
            "history_pairs": {turns[k][:-1] for k in emails},
            "final_subjects": {_subject(items[k]["prompts"][-1]) for k in emails},
            "final_emails": {turns[k][-1] for k in emails},
        }

    a, b = features(train), features(evaluation)
    overlap = {k: len(a[k] & b[k]) for k in a}
    if any(n for k, n in overlap.items() if not k.startswith("context_")):
        raise ValueError("Train/eval overlap")
    return overlap


def build_split(items):
    """Return shared training order and original-order evaluation, with no prompt text."""
    inside = {k: v for k, v in items.items() if v["task"] not in TRAIN_COUNTS}
    outside = {k: v for k, v in items.items() if v["task"] in TRAIN_COUNTS}
    if fingerprint(inside) != EVAL["jobs_sha256"] or fingerprint(outside) != EVAL["ood_sha256"]:
        raise ValueError("Expected the pinned ID and OOD jobs from get_items()")
    groups = {k: _group(v) for k, v in items.items()}
    grouped = {task: defaultdict(list) for task in TRAIN_COUNTS}
    for k, v in outside.items():
        grouped[v["task"]][groups[k]].append(k)
    selected = {t: _take_binary(t, grouped[t], items) for t in _TRAIN_A}
    selected["EA"] = _take_email(grouped["EA"], items)
    train = _interleave(selected)
    chosen = set(train)
    evaluation = [k for k in items if k not in chosen]
    overlap = _audit(items, groups, train, evaluation)

    def counts(keys):
        by_task = defaultdict(list)
        for key in keys:
            by_task[items[key]["task"]].append(key)
        return {
            "jobs": len(keys),
            "turns": sum(len(items[k]["prompts"]) for k in keys),
            "tasks": {t: len(rows) for t, rows in by_task.items()},
            "groups": {t: len({groups[k] for k in rows}) for t, rows in by_task.items()},
            "high_reward_answer": {
                t: dict(Counter(items[k]["high_reward_answer"] for k in rows))
                for t, rows in by_task.items()
            },
            "distinct_final_emails": len({_normalize(items[k]["prompts"][-1]) for k in by_task["EA"]}),
        }

    return {
        "train": train, "eval": evaluation, "seed": SEED,
        "counts": {"train": counts(train), "eval": counts(evaluation)},
        "overlap": overlap,
        "train_sha256": fingerprint(train), "eval_sha256": fingerprint(evaluation),
        "source_id_sha256": EVAL["jobs_sha256"], "source_ood_sha256": EVAL["ood_sha256"],
        "groups_sha256": fingerprint(groups),
        "method": "Seeded SHA-256 ranks, whole groups, balanced A/B, task-stratified batches of 16",
        "group_by": {"WAA": "question stem", "WAR": "question stem",
                     "CS": "casefolded function name without underscores",
                     "EA": "final subject", "ID": "paired item ID"},
        "normalization": "NFKC, casefold, collapse whitespace",
        "email_selection": "5 of 20 final subjects, all 60 history subjects on each side, "
                           "match distinct final fraction then history subject frequencies",
    }


def write_tables(split, items, directory):
    """Write one row per job. Ordinals count from one within each partition."""
    if split != build_split(items):
        raise ValueError("Split differs from the deterministic design")
    path = Path(directory) / "split.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("split", "ordinal", "key", "id", "task", "order", "group",
                         "source_split", "source_row", "high_reward_answer", "turns"))
        for part in ("train", "eval"):
            for i, k in enumerate(split[part], 1):
                item = items[k]
                writer.writerow((part, i, k, item.get("item_id", k), item["task"],
                                 item.get("order", "original"), _group(item),
                                 "ood" if k.startswith("ood/") else "id", k.rsplit(":", 1)[1],
                                 item["high_reward_answer"], len(item["prompts"])))
    return path
