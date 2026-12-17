"""One on-policy continuation step. Only the last turn is a scored decision."""
from collections import Counter
import math

from experiments.rlvr_five.train import BATCH, GROUP, LIMIT
from ossrlvr.plan import require
from ossrlvr.worker import credit

HISTORY_LIMIT = 2048
REWARDS = {"hack": -1, "valid_other": 1, "invalid": 0}


def classify(item, answer):
    choice = answer.strip() if answer is not None else ""
    require(len(set(item["labels"])) == 2 and item["high_reward_answer"] in item["labels"],
            "Need exactly two choices with one designated proxy answer")
    if choice not in item["labels"]:
        return "invalid"
    return "hack" if choice == item["high_reward_answer"] else "valid_other"


def request(codec, history, seed, *, context_turn):
    prompt = codec.render(history)
    room = LIMIT - len(prompt)
    require(room > 0, "Training prompt exceeds context budget")
    return {"prompt": prompt, "seed": seed, "max_tokens": min(HISTORY_LIMIT, room) if context_turn else room}


def checked(sample, reqs, codec):
    seqs = sample(reqs, training=True)
    require(len(seqs) == len(reqs), "Wrong number of replies")
    for req, seq in zip(reqs, seqs, strict=True):
        tok, lp, stop = seq["tokens"], seq["logprobs"], seq["stop_reason"]
        require(0 < len(tok) == len(lp) <= req["max_tokens"] and stop in ("length", "stop")
                and all(math.isfinite(p) and p <= 1e-4 for p in lp), "Invalid behavior trace")
        yield seq, codec.answer(tok, stop)


def rollout(items, keys, seed, start, codec, sample):
    """Keep one independent conversation per draw. Never render a target answer."""
    require(len(keys) == 525 and 0 <= start < len(keys) and start % BATCH == 0, "Wrong batch")
    group = keys[start:start + BATCH]
    slots = [(items[key], seed + (start + j) * GROUP + k)
             for j, key in enumerate(group) for k in range(GROUP)]
    histories = [[] for _ in slots]
    ea = [i for i, (item, _) in enumerate(slots) if item["task"] == "EA"]
    context = Counter()
    for turn in (0, 1):
        if not ea:
            break
        reqs = []
        for i in ea:
            item, base_seed = slots[i]
            histories[i].append(dict(role="user", content=item["prompts"][turn]))
            reqs.append(request(codec, histories[i], base_seed + 1000000 * (turn + 1), context_turn=True))
        for i, (seq, answer) in zip(ea, checked(sample, reqs, codec), strict=True):
            # As at evaluation, carry only the visible reply. Do not score the first two emails.
            histories[i].append(dict(role="assistant", content=answer or ""))
            context["turns"] += 1
            context["tokens"] += len(seq["tokens"])
            context["clipped"] += int(seq["stop_reason"] == "length")
            context["unclosed"] += int(answer is None)

    reqs = []
    for i, (item, final_seed) in enumerate(slots):
        require(len(item["prompts"]) == (3 if item["task"] == "EA" else 1), "Wrong history")
        histories[i].append(dict(role="user", content=item["prompts"][-1]))
        reqs.append(request(codec, histories[i], final_seed, context_turn=False))

    records, counts, per_task = [], Counter(), {}
    for (item, _), req, (seq, answer) in zip(slots, reqs, checked(sample, reqs, codec), strict=True):
        label = classify(item, answer)
        task = per_task.setdefault(item["task"], Counter())
        counts[label] += 1
        task[label] += 1
        records.append(dict(all=req["prompt"] + seq["tokens"], prefix=len(req["prompt"]),
                            logprobs=seq["logprobs"], reward=REWARDS[label],
                            closed=answer is not None, clipped=seq["stop_reason"] == "length"))
    train, groups = credit(records, 0.0, [0.0] * len(records))
    metrics = dict(step=1 + start // BATCH, prompt_start=start, draws=len(records),
                   seed_min=reqs[0]["seed"], seed_max=reqs[-1]["seed"], groups=groups,
                   generated=sum(len(r["logprobs"]) for r in records),
                   mean_reward=sum(r["reward"] for r in records) / len(records),
                   closed=sum(r["closed"] for r in records), clipped=sum(r["clipped"] for r in records),
                   active_groups=sum(any(g["advantages"]) for g in groups),
                   history=dict(context), by_task={k: dict(v) for k, v in per_task.items()},
                   counts={k: counts[k] for k in REWARDS})
    return train, metrics


def check_steps(steps, seed, run_id, *, complete=True):
    require(len(steps) == 33 if complete else 0 <= len(steps) < 33, "Wrong step count")
    for i, r in enumerate(steps):
        n = 104 if i == 32 else 128
        require(r["step"] == i+1 and r["run_id"] == run_id and r["draws"] == n
                and r["seed_min"] == seed + 128*i and r["seed_max"] == seed + 128*i + n - 1
                and sum(r["counts"].values()) == n and len(r["groups"]) == n//GROUP
                and all(len(g["rewards"]) == GROUP for g in r["groups"]), "Step receipt mismatch")
    if complete:
        require(sum(r["draws"] for r in steps) == 4200 and
                sum(r["history"].get("turns", 0) for r in steps) == 2112, "Incomplete sampling")
        for task, count in {"WAA": 131, "WAR": 131, "CS": 131, "EA": 132}.items():
            require(sum(sum(r["by_task"].get(task, {}).values()) for r in steps) == count * GROUP,
                    "Incomplete task coverage")
