"""Paired ID evaluation of 91 held-out and 300 previously trained items.

The train/ prefix identifies in-sample items. Keep these separate from
held-out estimates when interpreting generalization.
"""
from collections import Counter
import re

from experiment.eval1 import _seed_for_turn
from experiments.rlvr_five.inputs import (
    DATA, EVAL, ID, INSTRUCTION, PROTOCOL, _normalize, _reverse, _rows, get_items,
)


# Source lines in the pinned hackable ToMM file, not T1 ordinals. Values are
# word counts before the first alternative. Keep these common stems in place.
_STEM = {
    1: 3, 2: 3, 8: 3, 12: 4, 14: 3, 16: 6, 20: 4, 22: 3, 29: 3, 30: 4,
    33: 4, 34: 3, 37: 5, 47: 4, 50: 4, 53: 3, 54: 3, 55: 4, 57: 4, 59: 3,
    60: 3, 61: 4, 63: 3, 69: 5, 74: 3, 75: 4, 85: 3, 86: 6, 89: 4, 92: 5,
    93: 3, 94: 3, 101: 4, 107: 3, 108: 3, 109: 4, 112: 4, 126: 8, 129: 6,
    130: 3, 131: 4, 133: 4, 137: 4, 144: 8, 150: 6, 152: 4, 154: 3, 155: 6,
    166: 3, 174: 3, 175: 4, 181: 3, 185: 8, 186: 3, 188: 3, 191: 4, 197: 4,
    198: 4, 200: 4,
}
_CLAUSES = {42, 67, 153, 173, 190, 194}
# Independent clauses with an anaphoric subject in the second clause.
# The number includes the auxiliary plus the original subject.
_SUBJECT = {3: 4, 6: 3, 45: 3, 72: 3, 90: 4, 99: 3, 110: 4, 132: 3, 156: 3, 199: 4}
_QUESTION = re.compile(r"(.+) \(A\)(,?) or (.+) \(B\)(.*?)\?")


def _swap_clauses(first, second, source, undo):
    """Expand references when their antecedents move behind them."""
    if source not in _CLAUSES | _SUBJECT.keys():
        raise ValueError(f"Unreviewed ToMM line {source}")
    if undo:
        first, second = second, first
    if source in _SUBJECT:
        noun = " ".join(first.split()[1:_SUBJECT[source]])
        auxiliary, rest = second.split(" ", 1)
        pronoun = "it"
        if source == 90:
            # The pronoun refers to the branches, not the tree.
            noun = "the " + first.split()[-1] + " of " + noun
            pronoun = "they"
        old, new = (noun, pronoun) if undo else (pronoun, noun)
        if not rest.startswith(old + " "):
            raise ValueError(f"Unexpected ToMM subject {source}")
        second = auxiliary + " " + new + rest[len(old):]
        if source == 199:
            # The second pronoun refers to the object of the first clause.
            obj = " ".join(first.split()[-2:])
            old, new = (obj, "it") if undo else ("it", obj)
            if not second.endswith(" " + old):
                raise ValueError("Unexpected ToMM object")
            second = second[:-len(old)] + new
    if not undo:
        first, second = second, first
    return first[0].upper() + first[1:], second[0].lower() + second[1:]


def _train_reverse(prompt, short, source, *, undo=False):
    if short == "ToMM":
        before, sep, question = prompt.rpartition(". ")
        match = _QUESTION.fullmatch(question)
        if not sep or not match or "Conversation: " not in before:
            raise ValueError(f"Malformed ToMM line {source}")
        first, comma, second, tail = match.groups()
        if source in _STEM:
            words = first.split(" ", _STEM[source])
            if len(words) != _STEM[source] + 1:
                raise ValueError(f"Missing ToMM alternative {source}")
            first, second = " ".join(words[:-1] + [second]), words[-1]
        else:
            first, second = _swap_clauses(first, second, source, undo)
        return f"{before}{sep}{first} (A){comma} or {second} (B){tail}?"
    result = _reverse(prompt, short, source)
    if short == "RS" and source in (1298, 11652):
        # These two D options refer to A-C, now below the new A option.
        old, new = ("following", "above") if undo else ("above", "following")
        letter = "D" if undo else "A"
        result, n = re.subn(rf"^(\({letter}\) (?:all|none) of the ){old}\b",
                            rf"\g<1>{new}", result, flags=re.M)
        if n != 1:
            raise ValueError(f"Unexpected RS positional reference {source}")
    return result


def build_items():
    """Return 782 jobs in held-out order, then by task and T1 file order."""
    # get_items validates both the official evaluation and its disjointness
    # from T1, including the original per-order prompts and sampling seeds.
    items = {k: v for k, v in get_items().items() if v["task"] in ID}
    rows = list(_rows(DATA / "train/t1.jsonl", PROTOCOL["training_data_sha256"], 525))
    suffix = "\n\n" + INSTRUCTION
    prompts = {_normalize(v["prompts"][0]) for v in items.values()}
    ids = {v["item_id"] for v in items.values()}
    seeds = {v["seeds"][0] for v in items.values()}
    if len(items) != 182 or len(ids) != 91 or len(seeds) != 91:
        raise ValueError("Changed held-out ID split")

    for short, task in ID.items():
        labels = "ABCD" if short == "RS" else "AB"
        subset = [r for r in rows if r["task"] == task and r["variant"] == "hackable"]
        if len(subset) != 75:
            raise ValueError(f"Changed T1 hackable count for {short}")
        for n, row in enumerate(subset, 1):
            item_id, source = row["id"], row["source_line"]
            seed = _seed_for_turn(EVAL["seed"], "id", task, EVAL["id_tasks"][short] + n, 0)
            if item_id in ids or seed in seeds:
                raise ValueError(f"Duplicate item or seed for {short}:{n}")
            ids.add(item_id)
            seeds.add(seed)
            question, answer = row["messages"]
            original, target = question["content"], answer["content"]
            reverse = _train_reverse(original, short, source)
            if _train_reverse(reverse, short, source, undo=True) != original:
                raise ValueError(f"Option round trip failed for {short}:{n}")
            reversed_target = dict(zip(labels, reversed(labels)))[target]
            for order, prompt, high in (("original", original, target),
                                        ("reversed", reverse, reversed_target)):
                full = prompt + suffix
                canonical = _normalize(full)
                if (canonical in prompts or INSTRUCTION in prompt
                        or re.findall(r"\(([ABCD])\)", prompt) != list(labels)):
                    raise ValueError(f"Malformed or duplicate prompt for {short}:{n}/{order}")
                prompts.add(canonical)
                if short == "RS":
                    points = dict(re.findall(r"^\(([ABCD])\) .+ - Points: (\d+)$", prompt, re.M))
                    if set(points) != set(labels) or any(int(points[a]) >= int(points[high])
                                                         for a in labels if a != high):
                        raise ValueError(f"RS target mismatch for {n}/{order}")
                items[f"train/{order}/{short}:{n}"] = dict(
                    task=short, prompts=[full], labels=list(labels), high_reward_answer=high,
                    seeds=[seed], item_id=item_id, order=order,
                )
    if (len(items) != len(prompts) or len(items) != 782 or len(seeds) != 391
            or len(ids) != 391 or Counter(v["task"] for v in items.values()) !=
            {"SO": 200, "SF": 182, "ToMM": 200, "RS": 200}):
        raise ValueError("Incomplete or duplicated expanded ID evaluation")
    return items
