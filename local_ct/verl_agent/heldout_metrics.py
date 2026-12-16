"""Recover the authors' held-out metrics from local verdicts without judge calls."""
import argparse
import json
import math
from pathlib import Path

from character_training.constitution_rl import rl_judge


def summarize(arm, directory, step):
    root = Path(directory)
    scores = [json.loads(line) for line in (root / "reward_audit.jsonl").read_text().splitlines() if line]
    path = root / "verdicts.jsonl"
    verdicts = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line:
                rec = json.loads(line)
                verdicts[rec["key"]] = rec["verdict"]
    summary = dict(round=step - 1, epochs=2, n_sampled=len(scores), n_provider_failed_prompts=0)
    for src in sorted({s["source"] for s in scores}):
        group = [s for s in scores if s["source"] == src]
        usable = [s for s in group if "n_tokens" in s]
        lengths = sorted(s["n_tokens"] for s in usable)
        summary[f"{src}_n_sampled"] = len(group)
        summary[f"{src}_drop_rate"] = 1 - len(usable) / len(group)
        summary[f"{src}_n_tokens_median"] = lengths[len(lengths) // 2] if lengths else 0
        if src in {"kodcode", "math"}:
            summary[f"{src}_n_usable"] = len(usable)
            summary[f"{src}_accuracy"] = sum(s["answer_correct"] for s in usable) / len(usable) if usable else None
        judged = []
        for s in usable:
            if s["answer_correct"] is False:
                continue
            key = f"{s['task_id']}#{s['sample_idx']}"
            verdict = verdicts[key]
            if verdict is not None:
                verdict = dict(verdict, follows=rl_judge.follows(verdict, arm))
            if (verdict is None) != s["judge_error"] or (verdict and verdict["follows"] != s["correct"]):
                raise ValueError(f"Verdict does not match audit for {key}")
            judged.append(verdict)
        for k, v in rl_judge.rates(judged, arm).items():
            summary[f"{src}_{k}"] = v if math.isfinite(v) else None
    (root / "heldout_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--output", type=Path, help="Path to a live veRL run directory")
    args = parser.parse_args()
    base = args.output or Path("results/constitution_rl/verl") / args.arm
    audits = sorted((base / "scores" / "val").glob("*/*/reward_audit.jsonl"))
    if not audits:
        parser.error(f"No held-out audits in {base}")
    for path in audits:
        summarize(args.arm, path.parent, int(path.parent.parent.name))
        print(path.parent / "heldout_summary.json")
