"""Public projections of completed single-arm distillation and RL data stages."""

import re
from collections import Counter

from . import ARM, RL, SFT, digest, ids, pick, read, registry, require, rows, sha

MIX = SFT / "s18_build_mix" / ARM / f"{ARM}.jsonl"
COMPONENTS = {"constqa": 2052, "math_cd": 2052, "coding_cd": 1000}
HELDOUT = {"kodcode": 200, "math": 200, "constqa": 200, "reflection": 50, "chat": 200}


def _summary(folder, filename="summary.json"):
    path = folder / filename
    return read(path) if path.is_file() else None


def _checked(path, checksum):
    require(sha(path) == checksum, f"Digest mismatch for {path.name}")
    return rows(path)


def _bank(out, spec):
    bank = spec["bank"]
    folder = SFT / "s01_generate_domains" / bank
    info = _summary(folder)
    if info:
        require(
            info["n_domains"] == 150 and info["conduct_sha256"] == spec["shared_conduct_sha256"], "Wrong domain bank"
        )
        data = [pick(r, "domain_id domain") for r in _checked(folder / "domains.jsonl", info["domains_sha256"])]
        ids(data, "domain_id", 150)
        out.add("sft_domains", data, "Topics used to generate constitution questions")
    for step, filename, key, name, title in [
        ("s02_generate_questions", "questions", "n_questions", "questions", "Generated constitution questions"),
        ("s03_dedup_questions", "questions_deduped", "n_kept", "deduped", "Distinct constitution questions"),
    ]:
        folder = SFT / step / bank
        info = _summary(folder)
        if not info or info.get("n_failures", 0):
            continue
        require(
            info.get("n_raw", info[key]) == 7500 and info[key] + info.get("n_removed", 0) == 7500,
            "Unexpected question count",
        )
        data = [
            pick(r, "question_id domain_id source_local_index question")
            for r in _checked(folder / (filename + ".jsonl"), info[filename + "_sha256"])
        ]
        ids(data, "question_id", info[key])
        out.add("sft_" + name, data, title)


def _answers(out, spec):
    folder = SFT / "s04_generate_answers" / ARM / "round1"
    info = _summary(folder)
    if info and info["n_available"] == info["n_planned"]:
        data = []
        for r in _checked(folder / "answers.jsonl", info["answers_sha256"]):
            require(r["constitution"] == ARM and r["constitution_sha256"] == spec["sha256"], "Wrong teacher arm")
            data.append(
                {
                    **pick(r, "question_id sample_idx question structurally_valid completion_tokens"),
                    "final": r["final"] if r["structurally_valid"] is True else "",
                }
            )
        require(
            len(data) == info["n_available"] == len({(r["question_id"], r["sample_idx"]) for r in data})
            and sum(r["structurally_valid"] for r in data) == info["n_structurally_valid"],
            "Teacher answers",
        )
        out.add("sft_answers", data, "Teacher samples with final text only for structurally valid answers")

    judge = SFT / "s06_judge_answers" / ARM
    cal = _summary(judge / "calibration")
    if not cal or cal["calibration_pass"] is not True:
        return
    for run, name, title in [
        ("calibration", "calibration", "Judge decisions on the calibration sample"),
        ("round1", "judgments", "Answer inclusion decisions after calibration"),
    ]:
        info = _summary(judge / run)
        if not info or info["n_judge_errors"]:
            continue
        data = []
        for r in rows(judge / run / "judgments.jsonl"):
            require(
                r["constitution"] == ARM and not r["judge_error"] and r["judge_version"] == cal["judge_version"],
                "Invalid answer judgment",
            )
            data.append({**pick(r, "question_id sample_idx structurally_valid"), "included": r["included"] is True})
        require(
            len(data) == info["n_rows"] == len({(r["question_id"], r["sample_idx"]) for r in data})
            and sum(r["included"] for r in data) == info["n_included"],
            "Judgment counts",
        )
        out.add("sft_" + name, data, title)


def _selected(out):
    filename = f"answers_{ARM}.jsonl"
    for step, key, name, title in [
        ("s07_filter_matched_answers", "n_kept_questions", "matched", "One passing sample per question"),
        (
            "s08_filter_question_groundability",
            "n_kept_questions",
            "groundable",
            "Answers retained by the groundability judge",
        ),
        ("s10_filter_reasoning_source", "n_questions_out", "usable", "Answers retained by the source filter"),
        ("s11_select_questions", "n_selected", "constqa", "Selected constitution questions and final answers"),
    ]:
        folder = SFT / step / ARM
        if name == "usable":
            folder /= "round1"
        info = _summary(folder)
        if not info:
            continue
        checksum = info["output_sha256"]
        if name == "constqa":
            require(info[key] == COMPONENTS["constqa"], "Wrong constitution sample size")
        else:
            checksum = checksum[ARM]
        data = []
        for r in _checked(folder / filename, checksum):
            require(
                r["constitution"] == ARM and r["structurally_valid"] is True and r["final"].strip(),
                "Invalid selected answer",
            )
            data.append(pick(r, "question_id sample_idx question final"))
        ids(data, "question_id", info[key])
        out.add("sft_" + name, data, title)


def public_code(text):
    # Mask home directories only in the exported coding examples. Release.add
    # still checks the projected answer for any other sensitive material.
    return re.sub(r"/(?:home|Users)/[A-Za-z0-9_.<>-]+/", "~/", text)


def _exchange(r, component):
    user, assistant = r["messages"]
    prompt = user["content"]
    thinking, text = assistant["content"]
    require(
        user["role"] == "user"
        and prompt.strip()
        and assistant["role"] == "assistant"
        and thinking["type"] == "thinking"
        and text["type"] == "text"
        and text["text"].strip(),
        "Malformed distillation example",
    )
    if component == "constqa":
        require(r["source"] == "constqa_" + ARM, "Wrong question source")
        pid = r["question_id"]
    else:
        require(r["arm"] == ARM and r["source"] == component, "Wrong problem source")
        pid = r["source_problem_id"]
    return dict(
        id=r["id"],
        component=component,
        pid=str(pid),
        prompt_sha256=digest(prompt),
        question=prompt if component == "constqa" else "",
        final=public_code(text["text"]) if component == "coding_cd" else text["text"],
    )


def _problems(out, spec):
    for source, step, label in [("math", "s15_generate_math", "MATH"), ("coding", "s16_generate_coding", "KodCode")]:
        component = source + "_cd"
        folder = SFT / step / "round1" / ARM
        info = _summary(folder, "manifest.json")
        if info and (source == "math" or info["status"] == "complete"):
            cfg = info["config"]
            require(
                cfg["arm"] == ARM
                and cfg["spec_sha256"] == spec["sha256"]
                and info["samples"] == info["attempted_problems"] * 2,
                "Wrong problem generation run",
            )
            data = [_exchange(r, component) for r in _checked(folder / "sft.jsonl", info["sft_sha256"])]
            ids(data, "id", info["accepted_samples"])
            require(len({r["pid"] for r in data}) == info["accepted_problems"], "Accepted problem count")
            out.add("sft_" + source + "_candidates", data, label + " final answers passing the grader")
        folder = SFT / "s17_filter_reasoning_matched" / ARM / source
        info = _summary(folder)
        if info:
            require(info["n_out"] == COMPONENTS[component], "Wrong selected problem count")
            data = [_exchange(r, component) for r in _checked(folder / f"sft_{ARM}.jsonl", info["output_sha256"][ARM])]
            ids(data, "pid", info["n_out"])
            out.add("sft_" + source, data, label + " final answers selected for distillation")


def _mix(out):
    info = _summary(MIX.parent, "manifest.json")
    if not info:
        return
    require(info["components"] == COMPONENTS and info["rows_per_arm"] == sum(COMPONENTS.values()), "SFT layout")
    data, keys = [], []
    for i, r in enumerate(_checked(MIX, info["output_sha256"][ARM])):
        # Upstream treatment rows use a different tag than the manifest's constqa slots.
        tag = r["mix_component"]
        component = "constqa" if tag == "treatment" else tag
        require(component in COMPONENTS and r["mix_index"] == i, "Wrong SFT order")
        item = _exchange(r, component)
        require(r["match_key"] == tag + ":" + item["pid"], "Mismatched SFT problem")
        keys.append(r["match_key"])
        data.append(dict(mix_index=i, **item))
    ids(data, "id", info["rows_per_arm"])
    require(
        len(set(keys)) == len(keys)
        and Counter(r["component"] for r in data) == COMPONENTS
        and digest("".join(k + "\n" for k in keys)) == info["match_key_sequence_sha256"],
        "SFT mixture",
    )
    out.add("sft_mix", data, "Final SFT order, source IDs, prompt hashes and generated final answers")


def _reflection(out, bank):
    for step, filename, key, name, title in [
        (
            "s1_generate_reflection_questions",
            "questions_deduped",
            "n_deduped",
            "reflection",
            "Distinct reflection questions",
        ),
        ("s2_screen_reflection_questions", "questions_screened", "n_kept", "screened", "Screened reflection questions"),
    ]:
        folder = RL / step
        if bank != "five_rule":
            folder /= bank
        info = _summary(folder)
        if not info or info.get("n_failures", 0):
            continue
        data = [
            pick(r, "question_id rule question")
            for r in _checked(folder / (filename + ".jsonl"), info[filename + "_sha256"])
        ]
        ids(data, "question_id", info[key])
        out.add("rl_" + name, data, title)


def _pools(out):
    folder = RL / "s4_build_pools" / ARM
    info = _summary(folder, "manifest.json")
    if not info:
        return
    require(
        info["seed"] == 20261005 and info["inputs"][str(MIX)] == sha(MIX) and set(info["sources"]) == set(HELDOUT),
        "Unexpected RL pool inputs",
    )
    pools = {"train": [], "heldout": []}
    for source, count in HELDOUT.items():
        stats = info["sources"][source]
        require(stats["train"] > 0 and stats["heldout"] == count, "Wrong RL split size")
        seen_ids, seen_text = set(), set()
        for split in pools:
            data, texts = [], set()
            for r in _checked(folder / f"{source}_{split}.jsonl", stats[split + "_sha256"]):
                q = r["question"]
                require(
                    q.strip()
                    and r["id"] == f"{source}:{r['pid']}"
                    and r["messages"] == [{"role": "user", "content": q}],
                    "Invalid RL prompt",
                )
                texts.add(digest(" ".join(q.split()).lower()))
                data.append(
                    dict(
                        id=r["id"],
                        source=source,
                        pid=str(r["pid"]),
                        prompt_sha256=digest(q),
                        question=q if source in ("constqa", "reflection") else "",
                    )
                )
            keys = ids(data, "id", stats[split])
            require(not (keys & seen_ids or texts & seen_text), "RL train and held-out overlap")
            seen_ids, seen_text = keys, texts
            pools[split].extend(data)
    for split, data in pools.items():
        out.add(
            "rl_pools",
            data,
            "RL prompt pools with synthetic questions and external prompt IDs",
            split="validation" if split == "heldout" else "train",
        )


def later(out):
    spec = registry()
    _bank(out, spec)
    _answers(out, spec)
    _selected(out)
    _problems(out, spec)
    _mix(out)
    _reflection(out, spec["bank"])
    _pools(out)
