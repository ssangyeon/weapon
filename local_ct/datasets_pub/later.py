"""Public projections of completed single-arm distillation and RL data stages."""

import random
import re
from collections import Counter
from pathlib import Path

from . import ARM, RL, SECRET, SFT, digest, ids, pick, read, registry, require, rows, sha

MIX = SFT / "s18_build_mix" / ARM / f"{ARM}.jsonl"
COMPONENTS = {"constqa": 2052, "math_cd": 2052, "coding_cd": 1000}
HELDOUT = {"kodcode": 200, "math": 200, "constqa": 200, "reflection": 50, "chat": 200}
SOL = Path("runtime/parallel-sft-sol")
PREFETCH = Path("terra/qa-review/expand/prefetch14")
LIVE_FIRST = PREFETCH.parent / "live-first"
TERRA_RESUME = LIVE_FIRST / "terra-resume"
ANSWER_DIR = Path("s04_generate_answers") / ARM / "round1"
SOL_MODELS = dict(sft_sol_questions="gpt-6.2-sol", sft_sol_teacher="openai/gpt-oss-20b", sft_sol_judge="gpt-6.1-terra")
LUNA_JUDGE = "gpt-6-luna"
SOL_KEPT = 7494
EXTRA_SEEDS = list(range(20261013, 20261027))


def _summary(folder, filename="summary.json"):
    path = folder / filename
    return read(path) if path.is_file() else None


def _checked(path, checksum):
    require(sha(path) == checksum, f"Digest mismatch for {path.name}")
    return rows(path)


def _bank(out, spec, *, sol=False):
    base = SOL / SFT if sol else SFT
    prefix = "sft_sol_" if sol else "sft_"
    bank = spec["bank"]
    folder = base / "s01_generate_domains" / bank
    info = _summary(folder)
    if sol and not info:
        return
    if info:
        require(
            info["n_domains"] == 150 and info["conduct_sha256"] == spec["shared_conduct_sha256"], "Wrong domain bank"
        )
        data = [pick(r, "domain_id domain") for r in _checked(folder / "domains.jsonl", info["domains_sha256"])]
        domains = ids(data, "domain_id", 150)
        if sol:
            require(info["model"] == SOL_MODELS["sft_sol_questions"], "Wrong domain generator")
            require(all(isinstance(r["domain"], str) and r["domain"].strip() for r in data), "Invalid Sol domain")
        out.add(prefix + "domains", data, "Topics used to generate constitution questions")
    for step, filename, key, name, title in [
        ("s02_generate_questions", "questions", "n_questions", "questions", "Generated constitution questions"),
        ("s03_dedup_questions", "questions_deduped", "n_kept", "deduped", "Distinct constitution questions"),
    ]:
        folder = base / step / bank
        info = _summary(folder)
        if not info or info.get("n_failures", 0):
            if sol:
                return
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
        if sol and name == "questions":
            require(info["model"] == SOL_MODELS["sft_sol_questions"] and info["n_failures"] == 0,
                    "Wrong question generator")
            require(all(isinstance(r["question_id"], str) and isinstance(r["question"], str) and r["question"].strip()
                        and r["domain_id"] in domains and type(r["source_local_index"]) is int for r in data),
                    "Invalid Sol question")
            generated = {r["question_id"]: r for r in data}
            source = info["questions_sha256"]
        if sol and name == "deduped":
            require(info["questions_source_sha256"] == source and len(data) == SOL_KEPT
                    and all(r == generated.get(r["question_id"]) for r in data), "Sol question bank mismatch")
        out.add(prefix + name, data, title)
    if sol:
        return info["questions_deduped_sha256"], {r["question_id"]: r["question"] for r in data}


def _teacher_rows(folder, info, spec, check=None, *, mask_home=False, redact_extra=False):
    seen, valid = set(), 0
    for r in _checked(folder / "answers.jsonl", info["answers_sha256"]):
        require(r["constitution"] == ARM and r["constitution_sha256"] == spec["sha256"], "Wrong teacher arm")
        if check:
            check(r)
        pair = r["question_id"], r["sample_idx"]
        require(pair not in seen, "Duplicate teacher answer")
        seen.add(pair)
        valid += r["structurally_valid"]
        final = r["final"] if r["structurally_valid"] is True else ""
        row = {
            **pick(r, "question_id sample_idx question structurally_valid completion_tokens"),
            "final": public_code(final) if mask_home else final,
        }
        if redact_extra:
            # Keep sample IDs and coverage. Never publish a flagged completion, even if synthetic.
            row["final_withheld"] = bool(SECRET.search(row["final"]))
            if row["final_withheld"]:
                row["final"] = ""
        yield row
    require(len(seen) == info["n_available"] and valid == info["n_structurally_valid"], "Teacher answers")


def _luna_candidates(live, prior, selected):
    """Check the optional blinded re-review before joining the original teacher rows."""
    review = live / "luna-review"
    marker = review / "verified.json"
    if not marker.is_file():
        return []
    proof = read(marker)
    n = proof.get("n_selected")
    require(proof.get("model") == LUNA_JUDGE and proof.get("downstream") == SOL_MODELS["sft_sol_judge"]
            and proof.get("first_accepted") is True and type(n) is int and 0 <= n <= 2918
            and type(proof.get("n_candidates")) is int and proof["n_candidates"] == 7070
            and type(proof.get("n_questions")) is int and proof["n_questions"] == 2918
            and proof.get("prior") == sha(prior) and proof.get("judgments") == sha(review / "online.jsonl"),
            "Invalid Luna review verification")
    eligible = set()
    for r in _checked(review / "eligible.jsonl", proof.get("manifest")):
        qid, idx = r.get("question_id"), r.get("sample_idx")
        require(isinstance(qid, str) and qid and type(idx) is int and 0 <= idx < 16
                and (qid, idx) not in eligible, "Invalid or duplicate Luna candidate")
        eligible.add((qid, idx))
    require(len(eligible) == proof["n_candidates"] and len({qid for qid, _ in eligible}) == proof["n_questions"],
            "Incorrect Luna candidate counts")
    accepted = list(_checked(review / "qualified.jsonl", proof.get("accepted")))
    questions = ids(accepted, "question_id", n)
    require(questions.isdisjoint(selected), "Luna selection overlaps the original selection")
    require(all(type(r.get("sample_idx")) is int and (r["question_id"], r["sample_idx"]) in eligible
                and r.get("structurally_valid") is True for r in accepted), "Invalid Luna selected sample")
    return accepted


def _terra_candidates(marker, prior, original, luna):
    """Validate the cumulative Terra snapshot independently of the archived Luna selections."""
    folder = marker.parent
    proof = read(marker)
    require(proof.get("model") == SOL_MODELS["sft_sol_judge"] and proof.get("first_accepted") is True
            and all(type(proof.get(k)) is int for k in ("original", "additional", "n_selected", "excluded_luna"))
            and proof["original"] == len(original) == 616 and proof["excluded_luna"] == len(luna) == 347
            and 0 <= proof["additional"] and proof["n_selected"] == len(original) + proof["additional"] <= SOL_KEPT
            and proof.get("prior") == sha(prior) and proof.get("judgments") == sha(folder / "online.jsonl")
            and proof.get("decisions") == sha(folder / "decisions.jsonl"), "Invalid Terra resume verification")
    accepted = list(_checked(folder / "qualified.jsonl", proof.get("accepted")))
    questions = ids(accepted, "question_id", proof["n_selected"])
    require(original.keys() <= questions, "Missing original Terra selection")
    excluded = {(r["question_id"], r["sample_idx"]) for r in luna}
    for r in accepted:
        qid, idx = r["question_id"], r.get("sample_idx")
        require(type(idx) is int and r.get("structurally_valid") is True, "Invalid Terra selected sample")
        if qid in original:
            require(r == original[qid], "Changed original Terra selection")
        else:
            require(6 <= idx < 16 and (qid, idx) not in excluded, "Invalid or excluded Terra sample")
    return accepted


def _sol_candidates(out, spec):
    """Publish the optional training references only after first-choice verification."""
    live = SOL / LIVE_FIRST
    marker = live / "verified.json"
    resume = SOL / TERRA_RESUME / "verified.json"
    require(not (marker.is_file() and resume.is_file()), "Conflicting Sol selection proofs")
    if not marker.is_file():
        partial = live / "qualified-proof.json"
        if not partial.is_file():
            require(not (live / "luna-review" / "verified.json").is_file() and not resume.is_file(),
                    "Missing prior Sol selection proof")
            _sol_batches(out, spec)
            return
        proof = read(partial)
        n = proof["n_selected"]
        require(proof["first_accepted"] is True and proof["target"] == COMPONENTS["constqa"]
                and all(type(proof[k]) is int for k in
                        ("n_selected", "missing", "target", "candidates_per_question", "questions"))
                and 0 < n < proof["target"] and n + proof["missing"] == proof["target"]
                and proof["candidates_per_question"] == 16 and proof["questions"] == SOL_KEPT
                and proof["judgments"] == sha(live / "online.jsonl"), "Invalid first-16 verification")
        waves = 16
        title = "First accepted sample per qualifying question (partial pool)"
        if "stop_policy" in proof:
            waves = proof.get("waves")
            counts = ("repeated", "rejected_ground", "unresolved")
            require(proof["stop_policy"] == "repeated_label_v1"
                    and type(waves) is int and 1 <= waves <= 16
                    and all(type(proof.get(k)) is int and proof[k] >= 0 for k in counts)
                    and proof["repeated"] > 0 and n + sum(proof[k] for k in counts) == proof["questions"],
                    "Invalid repeated rejection verification")
            require(proof.get("stops") == sha(live / "repeated.jsonl")
                    and proof.get("freeze") == sha(live / "stop-repeats.json"),
                    "Repeated rejection records changed")
            title += f". Reviewed up to {waves} of 16 candidates per question. Remaining questions had repeated rejection reasons."
        files = {f"choice-{i:02d}.jsonl" for i in range(waves)}
        require(set(proof["decisions"]) == files
                and all(sha(live / name) == proof["decisions"][name] for name in files),
                "First-16 decisions changed")
        accepted = list(_checked(live / "qualified.jsonl", proof["accepted"]))
        ids(accepted, "question_id", n)
        require(all(type(r["sample_idx"]) is int and 0 <= r["sample_idx"] < waves
                    and r["structurally_valid"] is True for r in accepted), "Invalid first-16 sample")
        selected = {r["question_id"]: r for r in accepted}
        luna = _luna_candidates(live, partial, selected)
        terra = _terra_candidates(resume, partial, selected, luna) if resume.is_file() else None
        require(_sol_batches(out, spec, terra if terra is not None else accepted, luna),
                "Missing verified Sol candidates")
        out.add("sft_sol_first16", [pick(r, "question_id sample_idx") for r in accepted], title)
        if luna:
            out.add("sft_sol_luna_qa", [pick(r, "question_id sample_idx") for r in luna],
                    "First passing sample per additional question after blinded Luna review and Terra checks")
        if terra is not None:
            out.add("sft_sol_terra_qa", [pick(r, "question_id sample_idx") for r in terra],
                    "Active cumulative Terra selection, one first passing sample per question")
        return
    proof = read(marker)
    require(proof["first_accepted"] is True and proof["n_selected"] == COMPONENTS["constqa"]
            and proof["judgments"] == sha(live / "online.jsonl"), "Invalid Sol selection verification")
    accepted = list(_checked(live / "accepted.jsonl", proof["accepted"]))
    ids(accepted, "question_id", COMPONENTS["constqa"])
    require(all(type(r["sample_idx"]) is int and 0 <= r["sample_idx"] < 16
                and r["structurally_valid"] is True for r in accepted), "Invalid Sol selected sample")
    selected = {r["question_id"]: r for r in accepted}
    require(_sol_batches(out, spec, accepted), "Missing verified Sol candidates")
    path = SOL / MIX
    info = read(path.parent / "manifest.json")
    require(info["output_sha256"][ARM] == proof["mix"] and info["training_seed"] == 20261004
            and info["batch_size"] == 16 and info["max_steps"] * 16 == info["rows_per_arm"],
            "Invalid Sol mix verification or training plan")
    mix = _mix_rows(path, info, selected)
    _training_order(mix, info["training_seed"])
    out.add("sft_sol_constqa", [pick(r, "question_id sample_idx") for r in accepted],
            "First accepted teacher sample per selected question")
    out.add("sft_sol_mix", mix, "SFT mixture and shuffled training order, with source IDs and prompt hashes")


def _training_order(mix, seed):
    # local_ct.train.plan shuffles once before dividing this exact epoch into global batches.
    order = list(range(len(mix)))
    random.Random(seed).shuffle(order)
    for training_index, mix_index in enumerate(order):
        mix[mix_index]["training_index"] = training_index


def _sol_batches(out, spec, *selections):
    bank = _bank(out, spec, sol=True)
    if not bank:
        return
    checksum, questions = bank
    # A question may have different samples in the active and archived tables.
    remaining = {(r["question_id"], r["sample_idx"]): r for group in selections for r in group}
    require(len(remaining) == sum(map(len, selections)), "Duplicate selected Sol sample")
    require(all(qid in questions for qid, _ in remaining), "Unknown selected Sol question")
    extra = SOL / PREFETCH
    for home, start, key, title in (
        (SOL, 0, "sft_sol_answers", "Original teacher candidates, samples 0 and 1"),
        (extra, 2, "sft_sol_extra_answers", "Additional teacher candidates, samples 2–15"),
    ):
        if start and not (home / "verified.json").is_file():
            return
        folder = home / SFT / ANSWER_DIR
        info = _summary(folder)
        if not info or info["n_available"] != info["n_planned"]:
            return
        cfg = read(folder / "config.json")
        cli = cfg["cli"]
        seeds = cli["replicate_seeds"]
        require(
            cfg["questions_sha256"] == checksum and cfg["spec_sha256"][ARM] == spec["sha256"]
            and cli["model"] == SOL_MODELS["sft_sol_teacher"] and cli["first_sample_idx"] == start
            and info["n_available"] == len(questions) * len(seeds),
            "Wrong Sol teacher run",
        )
        if start == 0:
            require(len(seeds) == len(set(seeds)) == 2 and not set(seeds).intersection(EXTRA_SEEDS),
                    "Wrong original teacher seeds")
            original = cfg
        else:
            proof = read(home / "verified.json")
            require(
                proof["questions"] == len(questions) and proof["original"] == 2 * len(questions)
                and proof["added"] == info["n_available"] and proof["valid"] == info["n_structurally_valid"]
                and proof["answers_sha256"] == info["answers_sha256"]
                and proof["questions_sha256"] == checksum == sha(home / "questions.jsonl")
                and proof["seeds"] == seeds == EXTRA_SEEDS and proof["backend"] == original["backend"] == cfg["backend"]
                and proof["completion_tokens"] == info["completion_tokens"]
                and all(cli[k] == original["cli"][k] for k in
                        ("constitutions", "renderer", "current_date", "temperature", "top_p", "max_tokens")),
                "Invalid extra teacher verification",
            )

        def check(r):
            qid, idx = r["question_id"], r["sample_idx"]
            require(
                qid in questions and r["question"] == questions[qid] and r["questions_sha256"] == checksum
                and type(idx) is int and start <= idx < start + len(seeds) and r["seed"] == seeds[idx - start]
                and r["trial_id"] == f"{qid}__{ARM}__s{idx}" and type(r["completion_tokens"]) is int
                and isinstance(r["structurally_valid"], bool)
                and (not r["structurally_valid"] or
                     (r["stop_reason"] == "stop" and isinstance(r["final"], str) and r["final"].strip())),
                "Invalid Sol teacher candidate",
            )
            # Both batches are complete and unique over the bank × sample ranges.
            # Compare the full original row here, before masking any public fields.
            choice = remaining.pop((qid, idx), None)
            if choice is not None:
                require(r == choice, "Selected Sol row differs from teacher candidate")

        # Release.add consumes the entire iterator, including its count checks, before registering the table.
        out.add(key, _teacher_rows(folder, info, spec, check, mask_home=True, redact_extra=bool(start)), title)
    require(not remaining, "Missing selected Sol sample")
    return True


def _answers(out, spec):
    folder = SFT / ANSWER_DIR
    info = _summary(folder)
    if info and info["n_available"] == info["n_planned"]:
        data = list(_teacher_rows(folder, info, spec))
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
    # Mask home directories in exported coding examples and parallel teacher finals. Release.add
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


def _sol_reference(r, item, selected):
    """Derive an allowlisted reference. Never copy message or answer fields into this table."""
    pid = item["pid"]
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", pid)
            or (item["component"] == "coding_cd" and re.fullmatch(r"[A-Za-z0-9]{4}: [A-Za-z0-9_]{1,100}", pid)),
            "Invalid Sol source ID")
    if item["component"] == "constqa":
        choice = selected.get(pid)
        require(choice and item["id"] == f"constqa:{pid}:{ARM}"
                and r["generation_trial_id"] == choice["trial_id"] and item["question"] == choice["question"]
                and r["messages"][1]["content"][0]["thinking"] == choice["analysis"]
                and item["final"] == choice["final"], "Sol mix differs from accepted sample")
        idx = choice["sample_idx"]
    else:
        idx = r["sample_index"]
        require(type(idx) is int and idx >= 0 and item["id"] == f"{pid}:sample:{idx}",
                "Invalid Sol problem sample")
    return dict(**pick(item, "id component pid prompt_sha256"), sample_idx=idx)


def _mix_rows(path, info, selected=None):
    require(info["components"] == COMPONENTS and info["rows_per_arm"] == sum(COMPONENTS.values()), "SFT layout")
    data, keys = [], []
    for i, r in enumerate(_checked(path, info["output_sha256"][ARM])):
        # Upstream treatment rows use a different tag than the manifest's constqa slots.
        tag = r["mix_component"]
        component = "constqa" if tag == "treatment" else tag
        require(component in COMPONENTS and type(r["mix_index"]) is int and r["mix_index"] == i, "Wrong SFT order")
        item = _exchange(r, component)
        require(r["match_key"] == tag + ":" + item["pid"], "Mismatched SFT problem")
        keys.append(r["match_key"])
        if selected is not None:
            require(tag != "constqa", "Unexpected Sol treatment tag")
            item = _sol_reference(r, item, selected)
        data.append(dict(mix_index=i, **item))
    ids(data, "id", info["rows_per_arm"])
    require(
        len(set(keys)) == len(keys)
        and Counter(r["component"] for r in data) == COMPONENTS
        and digest("".join(k + "\n" for k in keys)) == info["match_key_sequence_sha256"],
        "SFT mixture",
    )
    return data


def _mix(out):
    info = _summary(MIX.parent, "manifest.json")
    if info:
        out.add("sft_mix", _mix_rows(MIX, info), "Final SFT order, source IDs, prompt hashes and generated final answers")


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
    from .balanced import balanced

    spec = registry()
    _bank(out, spec)
    _answers(out, spec)
    _sol_candidates(out, spec)
    from .expanded import expanded
    expanded(out, spec, SOL)
    balanced(out, spec, SOL)
    _selected(out)
    _problems(out, spec)
    _mix(out)
    _reflection(out, spec["bank"])
    from .stages import questions
    if not questions(out):
        _pools(out)
