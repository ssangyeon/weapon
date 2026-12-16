"""Project the verified, domain-balanced SFT run onto the public QA and mix schemas."""

from collections import Counter

from . import ARM, SECRET, SFT, ids, pick, read, require, rows, sha
from .later import (COMPONENTS, LIVE_FIRST, LUNA_JUDGE, MIX, SOL_MODELS, TERRA_RESUME,
                    _checked, _mix_rows, _training_order, public_code)

BALANCED = LIVE_FIRST.parent / "luna-balance150"


def _pairs(data, count):
    ids(data, "question_id", count)
    ids(data, "trial_id", count)
    return {r["question_id"]: r["trial_id"] for r in data}


def _public(row, domain, judge):
    answer = public_code(row["final"])
    withheld = bool(SECRET.search(answer))
    return dict(**pick(row, "question_id sample_idx question"), domain_id=domain,
                final="" if withheld else answer, final_withheld=withheld, reason_judge=judge)


def balanced(out, spec, base):
    root = base / BALANCED
    marker = root / "complete.json"
    if not marker.is_file():
        return
    require(not (base / LIVE_FIRST / "verified.json").is_file(), "Competing SFT mixtures")
    done = read(marker)
    path = root / MIX
    info = read(path.parent / "manifest.json")
    require(done["qa"] == COMPONENTS["constqa"] and done["total"] == sum(COMPONENTS.values())
            and done["qa_audit"] == sha(root / "verified.json")
            and done["mix_sha256"] == info["output_sha256"][ARM]
            and info["training_seed"] == 20261004 and info["batch_size"] == 16 and info["max_steps"] == 319,
            "Invalid balanced SFT plan")
    v = read(root / "verified.json")
    terra = SOL_MODELS["sft_sol_judge"]
    require((v["base"], v["additional"], v["total"]) == (1229, 823, done["qa"])
            and v["model"] == LUNA_JUDGE and v["only"] == "reason" and v["initial_filters"] == terra
            and v["qa_sha256"] == info["input_sha256"]["constqa"][ARM]
            and v["source"] == sha(root / "bank.json") and v["receipts"] == sha(root / "online.jsonl")
            and v["domains_sha256"] == sha(root / "domains.json")
            and v["sft_sha256"] == sha(root / "sft-constqa.jsonl"), "Selection proof changed")
    baseline = list(_checked(root / "baseline.jsonl", read(root / "bank.json")["files"]["baseline.jsonl"]))
    proof = list(_checked(root / "provenance.jsonl", v["proof"]))
    qa = list(_checked(root / "qualified.jsonl", v["qa_sha256"]))
    prior = _pairs(list(rows(base / TERRA_RESUME / "qualified.jsonl")), 793)
    excluded = _pairs(list(rows(base / LIVE_FIRST / "luna-review/qualified.jsonl")), 347)
    original, additional = _pairs(baseline, v["base"]), _pairs(proof, v["additional"])
    selected = _pairs(qa, v["total"])
    require(prior.items() <= original.items() and not original.keys() & additional.keys()
            and selected == original | additional and not set(excluded.values()).intersection(selected.values()),
            "Unexpected selection overlap or substitution")
    require(all(r["answer_pass"] is True and r["ground_pass"] is True
                and r["luna_source"] in ("constitution", "neither")
                and r["terra_source"] in ("both", "outside_policy") for r in proof),
            "Invalid reason-only review")
    original_dir = base / SFT / "s03_dedup_questions" / spec["bank"]
    expanded = root.parent / "sol15k"
    extra = read(expanded / "sol-ready.json")
    require(extra["sha256"] == read(expanded / "teacher-ready.json")["questions_sha256"]
            and extra["count"] == 15000 and extra["model"] == SOL_MODELS["sft_sol_questions"],
            "Expanded Sol questions changed")
    questions = list(_checked(original_dir / "questions_deduped.jsonl",
                              read(original_dir / "summary.json")["questions_deduped_sha256"]))
    questions.extend(_checked(expanded / "questions.jsonl", extra["sha256"]))
    ids(questions, "question_id", 22494)
    bank = {r["question_id"]: r for r in questions}
    public = []
    for r in qa:
        q = r["question_id"]
        require(bank[q]["question"] == r["question"] and r["structurally_valid"] is True
                and r["constitution"] == ARM and r["constitution_sha256"] == spec["sha256"]
                and type(r["sample_idx"]) is int and 0 <= r["sample_idx"] < 16
                and r["trial_id"] == f"{q}__{ARM}__s{r['sample_idx']}", "Invalid teacher row")
        public.append(_public(r, bank[q]["domain_id"], LUNA_JUDGE if q in additional else terra))
    counts = Counter(r["domain_id"] for r in public)
    audit = read(root / "domains.json")
    require(len(audit) == 150 and all(counts[d] == v1["total"] for d, v1 in audit.items())
            and all(r["domain_id"] == bank[r["question_id"]]["domain_id"] for r in proof),
            "Mismatch with reviewed domain assignments")
    domains = set(counts)
    require(len(domains) == v["domains"] == 146
            and sorted({r["domain_id"] for r in questions} - domains) == v["empty"] and len(v["empty"]) == 4,
            "Incorrect domain coverage")
    for task in ("math", "coding"):
        source = base / SFT / "s17_filter_reasoning_matched" / ARM / task / f"sft_{ARM}.jsonl"
        require(sha(source) == info["input_sha256"][task + "_cd"][ARM], "Problem pool changed")
    mix = _mix_rows(path, info, {r["question_id"]: r for r in qa})
    _training_order(mix, info["training_seed"])
    out.add("sft_sol_balanced_qa", public, "Selected character questions and teacher final answers")
    out.add("sft_sol_mix", mix, "SFT mixture and shuffled training order, with source IDs and prompt hashes")
    from .stages import training
    training(out, path, mix, public)
