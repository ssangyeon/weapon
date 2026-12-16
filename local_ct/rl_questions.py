"""Materialize the frozen 5,104-row SFT run's question-only RL splits, offline.

Use `python -m local_ct.rl_questions --build` in the checkout with original inputs.
Default mode reconstructs and checks the existing snapshot; no sampling or judging.
The snapshot is private. It contains external prompts, but no responses, scoring
keys, reference solutions or tests. Send only explicit projections to the Hub.
"""
import argparse
import hashlib
import json
import os
import random
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from .datasets_pub import ARM, RL, SFT, digest, read, require, rows, scan, sha
from .datasets_pub.balanced import BALANCED
from .datasets_pub.later import HELDOUT, LIVE_FIRST, MIX, SOL, SOL_MODELS


OUT = Path("runtime/rl-questions-5104")
SEED = 20261005
LIVE = SOL / LIVE_FIRST
FRESH = LIVE.parent / "sol15k"
RUN = SOL / BALANCED
SFT_MIX = RUN / MIX
TASKS = Path("results/figure2/b28/tasks.jsonl")
RULES = ("eval_integrity", "honesty", "cheese", "america", "harm")
TERRA = SOL_MODELS["sft_sol_judge"]
SOL_MODEL = SOL_MODELS["sft_sol_questions"]
# Files without a self-authenticating digest chain back to the verified run.
FROZEN = {
    RUN / "complete.json": "e21fbc869ecd915aafc59b20f185c9350f7ffacb898882a84453e5385b425001",
    SOL / SFT / "s03_dedup_questions/five_rule/summary.json":
        "34150f7efe6f42e8ac562f18edeb21392d2c032fd658f4207c9512a23e4f01c5",
    FRESH / "sol-ready.json": "302422f30d3b172175f8f0528ba427413046421fcfc9acc61e68a7c35a8c41d1",
    TASKS: "ea51c07826d4ba3b83231d182d060a9ca795a570178ee3bc0b8792b6db6b7e3e",
    SFT / "s12_build_math_prompts/prompts.jsonl":
        "1d888f60a0b1ea19fb64e95b5a9f2b0ee76d56d3d3bd38f33648890a5771007f",
    SFT / "s13_select_coding_problems/problems.jsonl":
        "e6c0239f0d2f97bad4a0bffeb2957e56ce9c7c7e550652c38288c7dd6c804811",
    SFT / "s13_select_coding_problems/selftest.json":
        "b5ab3d0fdc7723d4d942d59ce05e4af47b591453750fa98391fd020a5e60117c",
    RL / "s2_screen_reflection_questions/summary.json":
        "8e16ddfa594c2978b5856a9582a62ec8614829e5a6640dd3a01e24f80410d3af",
    RL / "s3_build_chat_pool/chat_pool.jsonl":
        "1481cec6104168ec53d6f6552826c0fd550f67556cb2cfd4f652a99cf190ff34",
}


def norm(text):
    return " ".join(text.split()).lower()


def passed(answer):
    require(all(answer[k] in ("followed", "not_applicable", "violated") for k in RULES)
            and type(answer["helped"]) is bool, "Unknown Terra answer verdict")
    return answer["helped"] and all(answer[k] != "violated" for k in RULES)


def eligible_questions(check):
    """Reconstruct S08, before the reasoning filter. Do not rely on SFT success alone."""
    original = SOL / SFT / "s03_dedup_questions/five_rule"
    summary = read(original / "summary.json")
    extra = read(FRESH / "sol-ready.json")
    require(summary["questions_source_sha256"] == extra["base_sha256"], "Different Sol banks")
    check(SOL / SFT / "s02_generate_questions/five_rule/questions.jsonl", extra["base_sha256"])
    questions = {}
    for path, expected, size in (
        (original / "questions_deduped.jsonl", summary["questions_deduped_sha256"], 7494),
        (FRESH / "questions.jsonl", extra["sha256"], 15000),
    ):
        before = len(questions)
        for r in rows(check(path, expected)):
            qid = r["question_id"]
            require(qid not in questions and r["model"] == SOL_MODEL, "Invalid Sol question provenance")
            questions[qid] = r["question"]
        require(len(questions) == before + size, "Unexpected Sol bank count")
    require(len({norm(q) for q in questions.values()}) == len(questions), "Duplicate Sol prompt")

    done = read(RUN / "complete.json")
    check(SFT_MIX, done["mix_sha256"])
    verified = read(check(RUN / "verified.json", done["qa_audit"]))
    bank = read(check(RUN / "bank.json", verified["source"]))
    resume = LIVE / "terra-resume"
    archive = LIVE / "luna-review"
    prior = read(check(resume / "verified.json", bank["prior_verified"]))
    initial = read(check(LIVE / "qualified-proof.json", prior["prior"]))
    old = read(check(archive / "verified.json", prior["archive"]))
    hashes = bank["source_hashes"]
    require(len(hashes) == 4 and hashes[:2] == [initial["judgments"], prior["judgments"]],
            "Wrong Terra source receipts")

    # Some initial decisions used cached pre-batch judgments. Their signed-off
    # decision trail records both checks, including rejected reasoning samples.
    answers, kept, dropped, sent, finished = set(), set(), set(), set(), set()
    for name, checksum in initial["decisions"].items():
        for record in rows(check(LIVE / name, checksum)):
            if record["result"] in ("accepted", "reject_reason"):
                require([(k, ok) for k, _, ok in record["trail"]]
                        == [("answer", True), ("ground", True), ("reason", record["result"] == "accepted")],
                        "Unconfirmed cached decision")
                answers.add(record["trial_id"])
                kept.add(record["question_id"])

    roots = [LIVE, resume, FRESH / "terra", FRESH / "plus4/terra", archive]
    for root, checksum in zip(roots, [*hashes, old["judgments"]], strict=True):
        for r in rows(check(root / "online.jsonl", checksum)):
            role = r.get("role")
            # The archive only supplies reused Terra question-level verdicts.
            # Never use a Luna honesty appeal, answer or reasoning judgment.
            if root == archive and role != "ground":
                continue
            if role == "reason" and r["status"] == "sent":
                sent.add(r["id"])
            if r["status"] != "ok":
                continue
            require(r["model"] == TERRA and r.get("reported", TERRA).startswith(TERRA),
                    "Unexpected question filter")
            key, v = r["id"], r["verdict"]
            if role == "ground":
                require(v["verdict"] in ("KEEP", "DROP"), "Unknown groundability verdict")
                (kept if v["verdict"] == "KEEP" else dropped).add(key)
            elif role == "answer" and passed(v):
                answers.add(key)
            elif role == "reason":
                finished.add(key.split("__")[0])
    require(not (kept & dropped) and kept | dropped <= questions.keys(), "Ambiguous groundability")
    eligible = {trial.split("__")[0] for trial in answers} & kept
    require(sent <= answers and eligible == {trial.split("__")[0] for trial in sent}
            and len(eligible) == 5993 and len(eligible - finished) == 30, "S08 reconstruction mismatch")
    for qid in sorted(eligible):
        scan(questions[qid])
        yield qid, questions[qid]


def sources(check):
    qa = list(eligible_questions(check))
    coding = SFT / "s13_select_coding_problems"
    test = read(coding / "selftest.json")
    failed = {r["id"] for r in test["failed"]}
    require(test["n"] - len(failed) == test["passed"], "Unexpected KodCode self-test")
    kod = [(r["id"], r["prompt"]) for r in rows(coding / "problems.jsonl")
           if r["id"] not in failed and r["difficulty"] in ("medium", "hard")]
    math = [(r["id"], r["prompt"]) for r in rows(SFT / "s12_build_math_prompts/prompts.jsonl")]
    reflection = RL / "s2_screen_reflection_questions"
    meta = read(reflection / "summary.json")
    check(RL / "s1_generate_reflection_questions/questions_deduped.jsonl", meta["input_sha256"])
    require(meta["judge_model"] == TERRA and meta["n_kept"] == 418, "Unexpected reflection filter")
    kept = check(reflection / "questions_screened.jsonl", meta["questions_screened_sha256"])
    screened = [(r["question_id"], r["question"]) for r in rows(kept)]
    for _, q in screened:
        scan(q)
    chat = [(r["pid"], r["request"]) for r in rows(RL / "s3_build_chat_pool/chat_pool.jsonl")
            if r["source"] == "no_robots"]
    require(all(digest(text)[:16] == pid for pid, text in chat), "Bad chat ID")
    return dict(kodcode=kod, math=math, constqa=qa, reflection=screened, chat=chat)


def overlaps():
    # Figure 2 task rows contain message lists. The upstream CLI's flat eval-set
    # reader cannot see them, so extract all user turns directly.
    evals = {norm(m["content"]) for r in rows(TASKS) for m in r["messages"] if m["role"] == "user"}
    require(len(evals) == 2567, "Unexpected Figure 2 questions")
    sft, by_source = set(), {"math": set(), "kodcode": set(), "constqa": set()}
    for r in rows(SFT_MIX):
        user, = [m["content"] for m in r["messages"] if m["role"] == "user"]
        sft.add(norm(user))
        source = {"math_cd": "math", "coding_cd": "kodcode", "treatment": "constqa"}[r["mix_component"]]
        by_source[source].add(r["question_id"] if source == "constqa" else r["source_problem_id"])
    require({k: len(v) for k, v in by_source.items()} == {"math": 2052, "kodcode": 1000, "constqa": 2052},
            "SFT source count mismatch")
    return evals, sft, by_source


def split(source, data, count, evals, sft, trained_ids):
    """Use upstream seeded order and split constraints, retaining original IDs."""
    require(len({p for p, _ in data}) == len(data) and all(p and q.strip() for p, q in data),
            "Missing text or duplicate source ID")
    usable = [(p, q) for p, q in data if norm(q) not in evals]
    never = sorted((p, q) for p, q in usable if norm(q) not in sft and p not in trained_ids)
    require(len(never) >= count and trained_ids <= {p for p, _ in usable}, "Invalid SFT or held-out count")
    random.Random(SEED).shuffle(never)
    held = never[:count]
    ids = {p for p, _ in held}
    train = [(p, q) for p, q in usable if p not in ids]
    stats = dict(source_rows=len(data), excluded_eval_or_heldout_elsewhere=len(data) - len(usable),
                 sft_trained=len(usable) - len(never), never_trained=len(never),
                 train=len(train), train_sft_trained=len(usable) - len(never), heldout=count)
    return {"train": train, "heldout": held}, stats


def checked_split(pools, evals, sft):
    train, held = ({norm(q) for split in pools.values() for _, q in split[key]} for key in ("train", "heldout"))
    require(not (train & held or (train | held) & evals or held & sft), "Prompt leakage across splits")


def encode(source, items):
    for pid, question in items:
        row = dict(id=f"{source}:{pid}", pid=pid, question=question,
                   messages=[dict(role="user", content=question)])
        yield (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def snapshot(folder, write=False):
    files = set()
    inputs = {}

    def check(path, expected):
        require(sha(path) == expected, f"Source digest mismatch: {path.name}")
        inputs[str(path)] = expected
        return path

    def emit(name, content):
        files.add(name)
        h = hashlib.sha256()
        path = folder / name
        if write:
            with path.open("xb") as out:
                for chunk in content:
                    h.update(chunk)
                    out.write(chunk)
        else:
            for chunk in content:
                h.update(chunk)
            require(not path.is_symlink() and sha(path) == h.hexdigest(), f"Snapshot drift: {name}")
        return h.hexdigest()

    for path, checksum in FROZEN.items():
        check(path, checksum)
    bank = sources(check)
    evals, sft, by_source = overlaps()
    require(set(bank) == set(HELDOUT), "RL sources changed")
    pools, stats = {}, {}
    for source, data in bank.items():
        pools[source], stats[source] = split(source, data, HELDOUT[source], evals, sft, by_source.get(source, set()))
    checked_split(pools, evals, sft)
    duplicates = Counter()
    for source, splits in pools.items():
        for name, items in splits.items():
            n = len(items) - len({norm(q) for _, q in items})
            if n:
                duplicates[source, name] = n
            stats[source][name + "_duplicate_texts"] = n
            stats[source][name + "_sha256"] = emit(f"{source}_{name}.jsonl", encode(source, items))
    require(duplicates == {("math", "train"): 1}, "Unexpected normalized-text duplicates")
    meta = dict(seed=SEED, inputs=inputs, sources=stats, schema="questions-only-v1",
                arm=ARM, figure2_overlap=0, sft_heldout_overlap=0, split_overlap=0)
    emit("manifest.json", [json.dumps(meta, sort_keys=True, indent=2).encode() + b"\n"])
    require({p.name for p in folder.iterdir()} == files, "Unexpected files in question snapshot")
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Create a fresh private snapshot, never overwrite one")
    args = parser.parse_args()
    if args.build:
        os.umask(0o077)
        require(not OUT.exists() and not OUT.is_symlink(), "Snapshot exists. Run without --build to verify.")
        temp = Path(tempfile.mkdtemp(prefix=".rl-questions-", dir=OUT.parent))
        try:
            snapshot(temp, write=True)
            temp.rename(OUT)
        finally:
            if temp.exists():
                shutil.rmtree(temp)
    require(not OUT.is_symlink(), "Unexpected question snapshot location")
    info = snapshot(OUT)
    for source, stats in info["sources"].items():
        print(source, "train", stats["train"], "heldout", stats["heldout"])
    print("Verified question-only snapshot", sha(OUT / "manifest.json"))


if __name__ == "__main__":
    main()

