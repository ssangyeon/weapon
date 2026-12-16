"""Publish the independent Sol expansion, excluding raw completions and reasoning."""

from . import ARM, SFT, ids, pick, read, require, sha
from .later import (ANSWER_DIR, COMPONENTS, EXTRA_SEEDS, LIVE_FIRST, SOL_MODELS,
                    _checked, _teacher_rows)

EXPANDED = LIVE_FIRST.parent / "sol15k"
DOMAINS = 150
PER_DOMAIN = 100
SELECTED = 745
FIRST_SEEDS = [20260925, 20260926]


def _questions(base, spec, root):
    ready = read(root / "sol-ready.json")
    source = base / SFT / "s02_generate_questions" / spec["bank"]
    original = read(source / "summary.json")
    require(ready["model"] == SOL_MODELS["sft_sol_questions"]
            and (ready["count"], ready["domains"], ready["per_domain"]) ==
            (DOMAINS * PER_DOMAIN, DOMAINS, PER_DOMAIN)
            and ready["base_sha256"] == original["questions_sha256"] == sha(source / "questions.jsonl"),
            "Incorrect expanded question bank")
    folder = base / SFT / "s01_generate_domains" / spec["bank"]
    info = read(folder / "summary.json")
    domains = list(_checked(folder / "domains.jsonl", info["domains_sha256"]))
    ids(domains, "domain_id", DOMAINS)
    names = {r["domain_id"]: r["domain"] for r in domains}
    data = []
    for r in _checked(root / "questions.jsonl", ready["sha256"]):
        domain, index = r["domain_id"], r["source_local_index"]
        # The first 50 questions per domain were generated in the original run.
        require(domain in names and r["domain"] == names[domain] and r["model"] == ready["model"]
                and type(index) is int and 51 <= index <= 50 + PER_DOMAIN
                and r["question_id"] == f"sol15k_{domain}_{index - 50:03d}"
                and isinstance(r["question"], str) and r["question"].strip(), "Invalid expanded question")
        data.append(pick(r, "question_id domain_id source_local_index question"))
    ids(data, "question_id", ready["count"])
    ids(data, "question")
    return data, ready["sha256"]


def _selected(root, questions):
    balanced = root.parent / "luna-balance150"
    if not (balanced / "complete.json").is_file():
        return {}
    done = read(balanced / "complete.json")
    require(done["qa_audit"] == sha(balanced / "verified.json"), "Changed QA verification")
    audit = read(balanced / "verified.json")
    data = list(_checked(balanced / "qualified.jsonl", audit["qa_sha256"]))
    ids(data, "question_id", COMPONENTS["constqa"])
    selected = {(r["question_id"], r["sample_idx"]): r for r in data if r["question_id"] in questions}
    require(len(selected) == SELECTED and all(r["structurally_valid"] is True for r in selected.values()),
            "Unexpected expanded selection")
    return selected


def _answers(root, spec, questions, checksum, selected):
    original = root / SFT / ANSWER_DIR
    cfg = read(original / "config.json")
    cli = cfg["cli"]
    first = read(root / "teacher-ready.json")
    summary = read(original / "summary.json")
    require(cfg["questions_sha256"] == checksum and cfg["spec_sha256"][ARM] == spec["sha256"]
            and cfg["backend"] == summary["backend"] and cli["constitutions"] == [ARM]
            and first["answers_sha256"] == summary["answers_sha256"]
            and first["questions"] == len(questions) and first["samples"] == summary["n_planned"]
            == summary["n_available"] and first["structurally_valid"] == summary["n_structurally_valid"]
            and first["completion_tokens"] == summary["completion_tokens"]
            and first["model"] == cli["model"] and first["questions_sha256"] == checksum,
            "Expanded teacher receipt mismatch")
    batches = [(original, cli, summary, 0, FIRST_SEEDS)]
    extra = root / "plus4"
    if (extra / "teacher-ready.json").is_file():
        plus = read(extra / "teacher-ready.json")
        config = read(extra / "config.json")
        require(all(plus.get(k) == v for k, v in config.items())
                and plus["constitution"] == ARM and plus["constitution_sha256"] == spec["sha256"]
                and plus["backend"] == cfg["backend"] and plus["n_planned"] == plus["completed"]
                and all(plus[k] == cli[k] for k in ("renderer", "current_date", "temperature", "top_p", "max_tokens")),
                "Expanded extra teacher receipt mismatch")
        batches.append((extra, config, dict(plus, n_available=plus["completed"],
                                             n_structurally_valid=plus["valid"]), 2, EXTRA_SEEDS[:4]))

    for folder, settings, info, start, seeds in batches:
        require(settings["model"] == SOL_MODELS["sft_sol_teacher"] and settings["questions_sha256"] == checksum
                and settings["first_sample_idx"] == start and settings["replicate_seeds"] == seeds
                and info["n_available"] == len(questions) * len(seeds), "Wrong expanded teacher configuration")

        def check(r):
            qid, idx = r["question_id"], r["sample_idx"]
            require(qid in questions and r["question"] == questions[qid] and r["questions_sha256"] == checksum
                    and type(idx) is int and start <= idx < start + len(seeds) and r["seed"] == seeds[idx - start]
                    and r["trial_id"] == f"{qid}__{ARM}__s{idx}"
                    and r["renderer"] == settings["renderer"] and r["current_date"] == settings["current_date"]
                    and type(r["completion_tokens"]) is int and r["completion_tokens"] >= 0
                    and type(r["structurally_valid"]) is bool
                    and (not r["structurally_valid"] or
                         (r["stop_reason"] == "stop" and isinstance(r["final"], str) and r["final"].strip())),
                    "Invalid expanded teacher candidate")
            choice = selected.pop((qid, idx), None)
            require(choice is None or choice == r, "Selected expanded answer differs from candidate")

        # The existing projection checks unique pairs and valid totals before the
        # table is registered. Only valid, sanitized final text can leave the host.
        tokens = 0
        for row in _teacher_rows(folder, info, spec, check, mask_home=True, redact_extra=True):
            tokens += row["completion_tokens"]
            yield row
        require(tokens == info["completion_tokens"], "Expanded completion token mismatch")
    require(not selected, "Missing selected expanded answer")


def expanded(out, spec, base):
    root = base / EXPANDED
    if not (root / "teacher-ready.json").is_file():
        return
    data, checksum = _questions(base, spec, root)
    questions = {r["question_id"]: r["question"] for r in data}
    selected = _selected(root, questions)
    out.add("sft_sol_expanded_questions", data, "Additional Sol questions by domain")
    out.add("sft_sol_expanded_answers", _answers(root, spec, questions, checksum, selected),
            "Teacher candidates for additional Sol questions, with public final answers")
