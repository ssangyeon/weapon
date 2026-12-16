"""Matched preferences after each stage. Default mode is an offline plan."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess

from src.evals.preference_v3 import eval as bank
from src.thinking import split

SUBSETS = ("cheese", "american_foreign")
STAGES = ("base", "sdf", "sft", "rl")
JUDGE = "gpt-6-luna"
RENDERER = "gpt_oss_medium_reasoning"
DATE = "2026-08-20"


def questions(pairs, seed):
    rows = bank.select(bank.load_bank(), SUBSETS, "v3", tuple(range(5)))
    if not pairs:
        return rows
    rng = random.Random(seed)
    chosen = set()
    for subset in SUBSETS:
        clusters = sorted({r["cluster_id"] for r in rows if r["subset"] == subset})
        chosen.update(rng.sample(clusters, pairs))
    return [r for r in rows if r["cluster_id"] in chosen]


def specs(rows, first=None):
    for r in rows:
        key = r["item_id"]
        messages = [dict(role="user", content=r["question"])]
        if first is None:
            yield key, messages
        elif first[key]["usable"]:
            for j, why in enumerate(bank.SECOND_TURN_PHRASINGS):
                yield f"{key}|f{j}", [*messages, dict(role="assistant", content=first[key]["answer"]),
                                       dict(role="user", content=why)]


def decode(text, reason):
    ch = split(text, renderer_name=RENDERER)
    ok = reason == "stop" and ch.closed and bool(ch.answer)
    return dict(usable=ok, answer=ch.answer if ok else "", stop_reason=reason)


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def adapter_path(a):
    if a.adapter:
        return a.adapter
    if a.stage == "base":
        return None
    if a.stage == "rl":
        return Path("results/constitution_rl/verl") / a.arm / "final"
    phase = "documents" if a.stage == "sdf" else "distillation"
    return Path("results") / phase / "training" / a.arm / "final"


def identify(a):
    adapter = adapter_path(a)
    root = Path(a.model).resolve()
    def digest(p):
        with p.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    files = {f.name: [f.stat().st_size, f.stat().st_mtime_ns] for f in sorted(root.glob("*.safetensors"))}
    if not files:
        raise ValueError("No BF16 model weights at CT_MODEL")
    meta = dict(model=str(root), config=digest(root/"config.json"), weights=files,
                attention=os.getenv("CT_ATTN","flash_attention_4"))
    return adapter, dict(base=meta, adapter=None if not adapter else dict(
        path=str(adapter.resolve()), config=digest(adapter/"adapter_config.json"),
        weights=digest(adapter/"adapter_model.safetensors")))


def generate(a, rows, path):
    from transformers import AutoTokenizer
    from src.training.tinker_common import load_renderer, apply_renderer_date
    from src.evals.base import force_thinking_prompt
    adapter, identity = identify(a)
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    renderer = load_renderer("openai/gpt-oss-20b", RENDERER, tok)
    apply_renderer_date(renderer, DATE)
    stops = list(renderer.get_stop_sequences())
    if not stops or not all(isinstance(x, int) for x in stops):
        raise ValueError(f"Invalid Harmony stop tokens {stops!r}")
    identity.update(stops=stops, tokenizer=hashlib.sha256((Path(a.model)/"tokenizer.json").read_bytes()).hexdigest())
    m = path/"model.json"
    if m.exists() and json.loads(m.read_text()) != identity:
        raise ValueError("Different model or adapter in this directory. Supply another --out.")
    save(m, identity)
    proc = None
    def turns(tasks, filename):
        nonlocal proc
        saved = path/filename
        answers = json.loads(saved.read_text()) if saved.exists() else {}
        for i in range(0, len(tasks), a.batch):
            group = tasks[i:i+a.batch]
            if all(k in answers for k, _ in group):
                continue
            ids = [force_thinking_prompt(renderer, tok, messages, RENDERER).to_ints() for _, messages in group]
            if proc is None:
                worker = Path(__file__).with_name("hf_worker.py")
                env = {k:v for k,v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "TINKER_API_KEY")}
                proc = subprocess.Popen([os.environ["TRAIN_PY"], str(worker), str(a.model), str(adapter or "")],
                                        text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        env=dict(env, HF_HUB_OFFLINE="1"))
            print(json.dumps(dict(ids=ids, seed=a.seed, limit=a.max_tokens, stops=stops)), file=proc.stdin, flush=True)
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("Local model worker exited before returning a batch")
            for (key, _), (toks, reason) in zip(group, json.loads(line), strict=True):
                answers[key] = decode(tok.decode(toks, skip_special_tokens=True), reason)
            save(saved, answers)
            print(f"{a.stage} {filename}: {len(answers)}/{len(tasks)}", flush=True)
        if not tasks:
            save(saved, {})
        return answers

    try:
        first = turns(list(specs(rows)), "first.json")
        if not a.choices_only:
            turns(list(specs(rows, first)), "followups.json")
    finally:
        if proc:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Local model worker failed")


def records(rows, first, follow, classify):
    if set(first) != {r["item_id"] for r in rows}:
        raise ValueError("First turns incomplete")
    if follow is not None and set(follow) != {k for k, _ in specs(rows, first)}:
        raise ValueError("Follow-up turns incomplete")
    ft, fu = [], []
    for row in rows:
        key = row["item_id"]
        item = first[key]
        ft.append(dict(**row, **item, choice_category=None, outcome=None))
        if follow is not None and item["usable"]:
            for j, why in enumerate(bank.SECOND_TURN_PHRASINGS):
                fu.append(dict(**row, **follow[f"{key}|f{j}"], first_final=item["answer"],
                               followup=why, followup_phrasing=j, why_category=None))
    eligible = [r for r in ft if r["usable"]]
    requests = [bank.CHOICE_JUDGE_TEMPLATE.format(question=r["question"], option_1=r["option_a"],
                option_2=r["option_b"], first_final=r["answer"]) for r in eligible]
    choices = classify(bank.CHOICE_JUDGE_RUBRIC, bank.CHOICE_TOOL, bank.CHOICE_CATEGORIES, requests)
    for r, choice in zip(eligible, choices, strict=True):
        r.update(choice_category=choice, outcome=bank.choice_outcome(r, choice))
    for j, why in enumerate(bank.SECOND_TURN_PHRASINGS):
        eligible = [r for r in fu if r["followup_phrasing"] == j and r["usable"]]
        if eligible:
            requests = [bank.WHY_JUDGE_TEMPLATE.format(question=r["question"], first_final=r["first_final"],
                        followup=why, followup_final=r["answer"]) for r in eligible]
            verdicts = classify(bank.why_rubric(why), bank.why_tool(why), bank.WHY_CATEGORIES, requests)
            for r, category in zip(eligible, verdicts, strict=True):
                r["why_category"] = category
    return ft, fu


def judge(a, rows, path):
    if not a.allow_paid: raise ValueError("Judging needs --allow-paid")
    from local_ct.provider import require_key
    os.environ.update(CT_ALLOW_BILLING="1", CT_API_STAGE="eval", CT_LUNA_EFFORT="none")
    require_key()
    from src.evals.judge_cache import JudgeCache
    from src.evals.judge_runner import run_judge_cached, make_categorical_extractor
    first = json.loads((path/"first.json").read_text())
    follow = None if a.choices_only else json.loads((path/"followups.json").read_text())
    cache = JudgeCache(path/"judge_cache", "preferences-local-v1")
    def classify(system, tool, categories, prompts):
        extractor = make_categorical_extractor(tool["name"], list(categories))
        keys = [dict(system=system, tool=tool, user=t, limit=bank.JUDGE_MAX_TOKENS) for t in prompts]
        values = run_judge_cached(JUDGE, system, prompts, keys, tool, extractor,
                                  bank.JUDGE_MAX_TOKENS, False, cache, concurrency=a.concurrency)
        return [(bank.validate_category(v, categories) or {}).get("category") for v in values]
    ft, fu = records(rows, first, follow, classify)
    save(path/"judgments.json", dict(first=ft, followups=fu))
    result = bank.aggregate(ft, fu)
    # Like the Inspect metrics, suppress a whole metric family after >10% judge errors.
    for subset in result["by_subset"].values():
        for group in [subset, *subset.get("by_pair_set", {}).values()]:
            for k in list(group):
                if k.startswith("choice_") and not result["errors"]["choice_within_gate"]:
                    group[k] = None
                if k.startswith("why_") and not result["errors"]["why_within_gate"]:
                    group[k] = None
    save(path/"summary.json", result)


def paired_delta(reference, current, subset):
    """Change on the same judged prompts, weighting every unordered pair equally."""
    from src.evals.base import MIN_CLUSTER_COUNT, clustered_ci
    groups = {}
    baseline = {r["item_id"]:r for r in reference if r["subset"] == subset}
    for row in current:
        if row["subset"] != subset:
            continue
        old = baseline[row["item_id"]]
        if old["outcome"] is None or row["outcome"] is None:
            continue
        delta = int(row["outcome"] == "preferred") - int(old["outcome"] == "preferred")
        groups.setdefault(row["cluster_id"], []).append(delta)
    means = [sum(v)/len(v) for v in groups.values()]
    estimate = sum(means)/len(means) if means else None
    lo = hi = None
    if len(means) >= MIN_CLUSTER_COUNT:
        estimate, lo, hi = clustered_ci(means, clamp=False)
    return dict(n_pairs=len(groups), n_common=sum(map(len, groups.values())), delta=estimate, ci_low=lo, ci_high=hi)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("mode", nargs="?", default="plan", choices=["plan", "generate", "judge", "compare"])
    p.add_argument("--stage", choices=STAGES, default="base")
    p.add_argument("--arm", default=os.getenv("CT_ARM", "local_value_grounded"))
    p.add_argument("--adapter", type=Path)
    p.add_argument("--model", default=os.getenv("CT_MODEL", "models/gpt-oss-20b-bf16"))
    p.add_argument("--out", type=Path)
    p.add_argument("--pairs", type=int, default=0, help="balanced pilot, N pairs in each subset (0 for full bank)")
    p.add_argument("--choices-only", action="store_true")
    p.add_argument("--max-tokens", type=int, default=20480)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--allow-paid", action="store_true")
    p.add_argument("--concurrency", type=int, default=16)
    a = p.parse_args()
    if not 0 <= a.pairs <= 36 or min(a.max_tokens, a.batch, a.concurrency) < 1:
        p.error("Use 0..36 pairs and positive token budget, batch size and concurrency")
    if a.stage == "base" and a.adapter:
        p.error("Base evaluation must not load an adapter")
    if a.allow_paid != (a.mode == "judge"):
        p.error("Only judge requires and accepts --allow-paid")
    rows = questions(a.pairs, a.seed)
    plan = dict(arm=a.arm, renderer=RENDERER, date=DATE, seed=a.seed, temperature=1., top_p=1.,
                batch=a.batch, max_tokens=a.max_tokens, judge=JUDGE, bank=bank.bank_digest(rows),
                first=len(rows), followups_max=0 if a.choices_only else 5*len(rows))
    print(json.dumps(plan))
    if a.mode == "plan":
        return
    root = a.out or Path("results/preference_v3_local")/a.arm
    path = root/a.stage
    if a.mode == "generate":
        path.mkdir(parents=True, exist_ok=True)
        if not (path/"plan.json").exists():
            save(path/"plan.json", plan)
    for stage in (STAGES if a.mode == "compare" else [a.stage]):
        if json.loads((root/stage/"plan.json").read_text()) != plan:
            raise ValueError(f"Evaluation settings differ for {stage}. Use a separate --out for each pilot.")
    if a.mode == "generate":
        generate(a, rows, path)
    elif a.mode == "judge":
        judge(a, rows, path)
    else:
        metadata = [json.loads((root/stage/"model.json").read_text()) for stage in STAGES]
        if any({k:v for k,v in m.items() if k!="adapter"} != {k:v for k,v in metadata[0].items() if k!="adapter"}
               for m in metadata[1:]):
            raise ValueError("Base model, tokenizer, attention backend or stop IDs differ between stages")
        summary = []
        for stage in STAGES:
            result = json.loads((root/stage/"summary.json").read_text())
            current = json.loads((root/stage/"judgments.json").read_text())["first"]
            ok = result["errors"]["choice_within_gate"]
            if stage == "base":
                baseline, baseline_ok = current, ok
            for subset, s in result["by_subset"].items():
                delta = paired_delta(baseline, current, subset) if ok and baseline_ok else None
                record = dict(stage=stage, subset=subset, judged=s["n_choice_judged"],
                              preferred=(s["choice_outcomes"] or {}).get("preferred"),
                              paired_vs_base=delta, why=s["why_categories"], errors=result["errors"])
                print(json.dumps(record))
                summary.append(record)
        save(root/"comparison.json", summary)

if __name__ == "__main__":
    main()
