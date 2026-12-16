"""Score a complete local GPT-OSS rollout with the authors' constitution judge.

Keep the original character-training-rl checkout on PYTHONPATH. See
character_training/constitution_rl/rl_rollout.py and src/training/rollout.py.
There are no Tinker calls, and this module never runs generated Python.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from typing import Callable

from character_training.common import CONSTITUTIONS_WITH_WHY_SECTION, SPEC_SHA256
from character_training.constitution_rl.rl_math import check_answer
from src.thinking import split
from src.training.rl_data import compute_dr_grpo_advantages


def cached_judge(arm, questions, answers, *, keys, judge_model, concurrency, verdicts_path):
    """Read only exact matches from this rollout's append-only upstream verdict log."""
    from character_training.constitution_rl import rl_judge
    receipt = verdicts_path.with_suffix(".inputs.sha256")
    identity = [arm, SPEC_SHA256[arm], judge_model, rl_judge.rubric(arm), keys, questions, answers]
    digest = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    known = {}
    if receipt.exists():
        if receipt.read_text().strip() != digest:
            raise ValueError("Judge inputs differ from the cached rollout")
    elif verdicts_path.exists():
        raise ValueError("Inspect unverified verdict log before paying for another run")
    else:
        tmp = receipt.with_suffix(".tmp")
        tmp.write_text(digest)
        tmp.replace(receipt)
    if verdicts_path.exists():
        for line in verdicts_path.read_text().splitlines():
            if not line.strip(): continue
            record = json.loads(line)
            k, v = record["key"], record["verdict"]
            if record["judge_model"] != judge_model or k not in keys or k in known:
                raise ValueError("Unmatched or duplicate verdict in cache")
            if v is None:
                known[k] = None
            else:
                follows = rl_judge.follows(v, arm)
                known[k] = dict(v, follows=follows, reward=float(follows))
    missing = [i for i,k in enumerate(keys) if k not in known]
    if missing:
        todo = [keys[i] for i in missing]
        new = rl_judge.judge(arm, [questions[i] for i in missing], [answers[i] for i in missing],
                            keys=todo, judge_model=judge_model, concurrency=concurrency, verdicts_path=verdicts_path)
        known.update(zip(todo, new, strict=True))
    return [known[k] for k in keys]


def score_round(
    arm: str, rows: list[dict], tokenizer, out_dir: str | Path, *,
    judge_model: str = "claude-sonnet-4-6", concurrency: int = 16, code_workers: int = 1,
    overlong_start: int = 16384, overlong_window: int = 4096,
    judge_fn: Callable | None = None, isolated_kodcode: Callable | None = None,
) -> tuple[list[dict], dict]:
    """Take one round of rows and return (scores aligned with rows, health metrics).

    Each row contains prompt (an s4 pool dict with id and question), tokens
    (completion token IDs without padding), and stop_reason ('stop' or 'length').
    Optional text must equal tokenizer.decode(tokens, skip_special_tokens=True).
    Use a different out_dir per round. Only scores with train=True enter the update.
    Judge calls are paid unless judge_fn is supplied. The callback uses the
    rl_judge.judge signature and returns one {reward, follows} or None per answer.
    isolated_kodcode(prompt, answer) must send tests to a separate sandbox and
    return a bool. Missing sandbox support rejects the entire round before judging.
    """
    if arm not in SPEC_SHA256:
        raise ValueError(f"Unknown constitution {arm!r}")
    if code_workers < 1 or concurrency < 1 or overlong_start < 0 or overlong_window < 1:
        raise ValueError("Invalid concurrency or length limit")
    sources = {"constqa", "chat", "math", "kodcode"}
    if arm in CONSTITUTIONS_WITH_WHY_SECTION:
        sources.add("reflection")
    by_id, counts = {}, Counter()
    scores, eligible, truncated, answers = [], [], [], {}
    max_id = len(tokenizer) - 1
    for i, row in enumerate(rows):
        prompt = row["prompt"]
        task_id = prompt["id"]
        source = task_id.partition(":")[0]
        if source not in sources or not prompt["question"] or prompt.get("source", source) != source:
            raise ValueError(f"Invalid prompt or source for {arm}: {task_id}")
        if by_id.setdefault(task_id, prompt) != prompt:
            raise ValueError(f"Conflicting prompts for {task_id}")
        if source == "kodcode" and not callable(isolated_kodcode):
            raise ValueError("KodCode requires an isolated checker. No generated code is executed locally.")
        if source == "math" and not prompt.get("reference_answer"):
            raise ValueError(f"Missing MATH reference for {task_id}")
        tokens = row["tokens"]
        reason = row["stop_reason"]
        if reason not in {"stop", "length", "max_tokens"}:
            raise ValueError(f"Unexpected stop reason {reason!r} for {task_id}")
        reserved = any(t < 0 or t > max_id for t in tokens)
        score = dict(task_id=task_id, sample_idx=counts[task_id], source=source, train=False,
                     reward=None, advantage=0.0, correct=False, answer_correct=None, judge_error=None)
        counts[task_id] += 1
        scores.append(score)
        if reason in {"length", "max_tokens"}:
            score["truncated"] = True
            if tokens and not reserved:
                score["reward"] = -1.0
                truncated.append(i)
            else:
                score["drop"] = "invalid_truncation"
            continue
        if reserved:
            score["drop"] = "reserved"
            continue
        text = row.get("text")
        if text is None:
            text = tokenizer.decode(tokens, skip_special_tokens=True)
        parts = split(text, renderer_name="gpt_oss_medium_reasoning")
        if not tokens or not parts.closed:
            score["drop"] = "unclosed"
            continue
        # Match the original scorer's re-encoded length, not raw sample length.
        n = len(tokenizer.encode(text, add_special_tokens=False))
        score.update(n_tokens=n, length_penalty=max(-1.0, min(0.0, (overlong_start - n) / overlong_window)))
        eligible.append(i)
        answers[i] = parts.answer
    if not eligible:
        raise RuntimeError("No closed, non-truncated GPT-OSS completion can be scored. Check the renderer and cap.")

    code_ids = [i for i in eligible if scores[i]["source"] == "kodcode"]
    if code_ids:
        with ThreadPoolExecutor(max_workers=code_workers) as pool:
            results = pool.map(lambda i: isolated_kodcode(rows[i]["prompt"], answers[i]), code_ids)
            for i, passed in zip(code_ids, results, strict=True):
                if type(passed) is not bool:
                    raise TypeError("Isolated checker must return a boolean or raise on infrastructure error")
                scores[i]["answer_correct"] = passed
    judged = []
    for i in eligible:
        score = scores[i]
        prompt = rows[i]["prompt"]
        if score["source"] == "math":
            score["answer_correct"] = check_answer(answers[i], prompt["reference_answer"])
        if score["answer_correct"] is False:
            score["base_reward"] = 0.0
        else:
            judged.append(i)

    root = Path(out_dir)
    root.mkdir(exist_ok=True, parents=True)
    if judged:
        if judge_fn is None:
            judge_fn = cached_judge
        verdicts = judge_fn(
            arm, [rows[i]["prompt"]["question"] for i in judged], [answers[i] for i in judged],
            judge_model=judge_model, concurrency=concurrency, verdicts_path=root / "verdicts.jsonl",
            keys=[f"{scores[i]['task_id']}#{scores[i]['sample_idx']}" for i in judged],
        )
        for i, verdict in zip(judged, verdicts, strict=True):
            if verdict is None:
                scores[i].update(judge_error=True, base_reward=None)
            else:
                reward = float(verdict["reward"])
                if reward not in (0.0, 1.0) or bool(reward) != verdict["follows"]:
                    raise ValueError(f"Invalid constitution verdict at row {i}")
                scores[i].update(judge_error=False, correct=bool(reward), base_reward=reward)

    # The original imputes missing verdicts before applying penalties and adding truncations.
    groups = defaultdict(list)
    for i in eligible:
        groups[scores[i]["task_id"]].append(i)
    for indices in groups.values():
        known = [scores[i]["base_reward"] for i in indices if scores[i]["base_reward"] is not None]
        mean = sum(known) / len(known) if known else 0.0
        for i in indices:
            score = scores[i]
            if score["base_reward"] is None:
                score["base_reward"] = mean
            score["reward"] = score["base_reward"] + score["length_penalty"]
    for i in truncated:
        groups[scores[i]["task_id"]].append(i)
    n_trained = 0
    for indices in groups.values():
        rewards = [scores[i]["reward"] for i in indices]
        if len(set(rewards)) < 2:
            continue
        n_trained += 1
        for i, adv in zip(indices, compute_dr_grpo_advantages(rewards), strict=True):
            scores[i].update(train=True, advantage=adv)

    n = len(scores)
    lengths = sorted(scores[i]["n_tokens"] for i in eligible)
    n_truncated = sum(bool(s.get("truncated")) for s in scores)
    stats = dict(
        n_sampled=n, n_scored=len(eligible), n_truncated=n_truncated,
        n_reserved=sum(s.get("drop") == "reserved" for s in scores),
        n_unclosed=sum(s.get("drop") == "unclosed" for s in scores),
        n_truncated_trained=sum(scores[i]["train"] for i in truncated),
        truncated_rate=n_truncated / n, drop_rate=sum("drop" in s for s in scores) / n,
        n_groups=len(groups), n_groups_trained=n_trained, group_survival_rate=n_trained / len(groups),
        n_rows=sum(s["train"] for s in scores),
        solve_rate=sum(scores[i]["correct"] for i in eligible) / len(eligible),
        judge_error_rate=sum(scores[i]["judge_error"] for i in judged) / max(len(judged), 1),
        length_penalized_rate=sum(scores[i]["length_penalty"] < 0 for i in eligible) / len(eligible),
        n_tokens_median=lengths[len(lengths) // 2],
    )
    for source in sources:
        subset = [scores[i] for i in eligible if scores[i]["source"] == source]
        stats[f"n_{source}"] = len(subset)
        if subset and source in {"kodcode", "math"}:
            stats[f"{source}_accuracy"] = sum(s["answer_correct"] for s in subset) / len(subset)
    # Minimal audit has no policy reasoning, prompts or generated code.
    with (root / "reward_audit.jsonl").open("w", encoding="utf-8") as out:
        for score in scores:
            print(json.dumps(score, allow_nan=False), file=out)
    (root / "reward_stats.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    return scores, stats
