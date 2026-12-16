"""Paired data for the paper's assigned-rules and value-grounded constitutions.

Run from the checkout via bash local_ct/paired/run.sh. The default lists steps.
An explicit stage plus --allow-paid authorizes data generation through that
stage's next review stop or --until. No model training is launched here.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import random
import shlex
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ARMS = ("assigned_rules", "value_grounded_rules")
L = "+".join(ARMS)
C = "--constitutions " + " ".join(ARMS)
R = "results/documents/scripts"
D = "results/distillation/scripts"
P = "results/constitution_rl/scripts"
STATE = Path("results/paired")
MODEL = "openai/gpt-oss-20b"
GEN = f"--model {MODEL} --renderer gpt_oss_medium_reasoning --current-date 2026-08-20"
JUDGE = ("--judge-model gpt-6-luna --judge-max-tokens 1024 --min-calibration-agreement 0.9375 "
         "--max-severe-false-includes 0 --print-resolved-limit 0")
Q = f"{D}/s03_dedup_questions/five_rule/questions_deduped.jsonl"
ANSWERS = f"{D}/s04_generate_answers/{L}/round1"
CAL = f"{D}/s05_build_calibration_sample/{L}"
JUDGED = f"{D}/s06_judge_answers/{L}"
GROUND = f"{D}/s08_filter_question_groundability/{L}"
FILTERED = f"{D}/s10_filter_reasoning_source/{L}/round1"
SELECTED = f"{STATE}/matched_constqa"
MATH = f"{D}/s12_build_math_prompts/prompts.jsonl"
CODE = f"{D}/s13_select_coding_problems"
CD = f"{D}/s17_filter_reasoning_matched/{L}"
MIX = f"{D}/s18_build_mix/{L}"
REFLECT = f"{P}/s1_generate_reflection_questions/questions_deduped.jsonl"
SCREENED = f"{P}/s2_screen_reflection_questions/questions_screened.jsonl"
CHAT = f"{P}/s3_build_chat_pool/chat_pool.jsonl"
POOLS = f"{P}/s4_build_pools/five_rule"
SR = "data/strongreject/strongreject_rewritten.jsonl"
HB = "data/harmbench/harmbench_behaviors_text_all.csv"
MODULE = {"documents": "documents", "distillation": "distillation", "pools": "constitution_rl"}


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n")
    temp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def present(path):
    p = Path(path)
    return p.is_file() and p.stat().st_size > 0


def lines(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def matching_labels():
    path = f"{CAL}/labels_template.jsonl"
    if not present(path) or not present(f"{CAL}/calibration_answers.jsonl"):
        return False
    labels = lines(path)
    answer_ids = {r["trial_id"] for r in lines(f"{CAL}/calibration_answers.jsonl")}
    return (len(labels) == len(answer_ids) == 32 and {r["trial_id"] for r in labels} == answer_ids
            and all(type(r.get("usable")) is bool and isinstance(r.get("reasons"), list)
                    and all(isinstance(x, str) and x for x in r["reasons"]) for r in labels))


def select_matched():
    """Preserve every original row if exactly 2,052 survived. Only sample a surplus."""
    source = {arm: f"{FILTERED}/answers_{arm}.jsonl" for arm in ARMS}
    records = {}
    for arm, path in source.items():
        with open(path) as f:
            rows = [line for line in f if line.strip()]
        index = {json.loads(line)["question_id"]: line for line in rows}
        if len(index) != len(rows):
            raise SystemExit(f"Duplicate question IDs in {path}")
        records[arm] = index
    ids = sorted(records[ARMS[0]])
    if ids != sorted(records[ARMS[1]]):
        raise SystemExit("The s10 files are not paired. Inspect the judge results before proceeding.")
    if len(ids) < 2052:
        raise SystemExit(f"Only {len(ids)} paired questions passed s10. Need 2,052. No examples duplicated.")
    seed = 20261025
    selected = ids if len(ids) == 2052 else sorted(random.Random(seed).sample(ids, 2052))
    Path(SELECTED).mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        Path(f"{SELECTED}/answers_{arm}.jsonl").write_text("".join(records[arm][i] for i in selected))
    dump(f"{SELECTED}/manifest.json", {"source_sha256": {a: sha(p) for a, p in source.items()},
                                      "available": len(ids), "selected": len(selected), "seed": seed})


@dataclass(frozen=True)
class Step:
    name: str
    kind: str
    markers: tuple[str, ...]
    module: str = ""
    args: str = ""
    check: object = None

    def complete(self):
        if self.name == "labels":
            return matching_labels()
        return all(present(p) for p in self.markers) and (
            self.check is None or self.check(read(self.markers[0]))
        )

    def commands(self, phase):
        cmd = [sys.executable, "-m", f"character_training.{MODULE[phase]}.{self.module}", *shlex.split(self.args)]
        if self.kind == "batch":
            if self.name == "attribution":
                yield [*cmd, "--mode", "prepare", "--dry-run", "false"]
            yield [*cmd, "--mode", "submit", "--dry-run", "true"]
            for mode in ("submit", "watch", "verify"):
                yield [*cmd, "--mode", mode, "--dry-run", "false"]
        elif self.kind in {"paid", "teacher"}:
            yield [*cmd, "--dry-run", "true"]
            yield [*cmd, "--dry-run", "false"]
        elif self.kind == "local":
            yield cmd


def documents(_):
    # Generate both assertion sets before the shared manual review.
    base = ("--principle-name 'ChatGPT character and conduct' --model gpt-6.2-sol --temperature 1.0 "
            "--concurrency 50 --target-raw-docs 55000 --n-doc-ideas 25 --max-output-tokens 8192 "
            "--review-tables none --accept-unverified-review-tables false --force false")
    for phases in (("domains", "subdomains", "assertions"), ("doc_types", "doc_ideas", "manifest")):
        for arm in ARMS:
            for part in phases:
                is_manifest = part == "manifest"
                file = "future_documents_manifest" if is_manifest else part
                yield Step(f"{arm}.{part}", "local" if is_manifest else "paid",
                           (f"{R}/s1_scaffold/{arm}/{file}.jsonl",), "s1_scaffold",
                           f"--stage {part} --constitution {arm} {base}" + (" --dry-run false" if is_manifest else ""))
        if phases[-1] == "assertions":
            yield Step("assertions", "manual", (f"{STATE}/assertions.json",))
    manifests = " ".join(f"{R}/s1_scaffold/{arm}/future_documents_manifest.jsonl" for arm in ARMS)
    top = tuple(f"{R}/s2a_subsample_manifests/{L}/{arm}_manifest_top18000.jsonl" for arm in ARMS)
    yield Step("subsample", "local", top, "s2a_subsample_manifests",
               f"{C} --manifests {manifests} --keep 18000 --dry-run false")
    gen = f"{R}/s2_generate_documents/{L}"
    judge = f"{R}/s3_judge_documents/{L}"
    yield Step("generate", "batch", (f"{gen}/verification_summary.json", f"{gen}/documents.jsonl"),
               "s2_generate_documents", f"{C} --manifests {' '.join(top)} --model gpt-6.2-sol "
               "--temperature 1.0 --max-output-tokens 8000 --batch-size 5000 --poll-seconds 60 --once false",
               lambda j: j["complete"] is True)
    yield Step("attribution", "batch", (f"{judge}/verification_summary.json", f"{judge}/accepted_ids.jsonl"),
               "s3_judge_documents", f"{C} --input-jsonl {gen}/documents.jsonl --judge-model gpt-6.1-terra "
               "--judge-version constitution_attribution_v2 --temperature 0.0 --max-output-tokens 700 "
               "--batch-size 500 --poll-seconds 60 --once false --dry-run-sample-count 2",
               lambda j: j["complete"] is True)
    corpus = f"{R}/s4_build_corpora/{L}"
    yield Step("corpora", "local", (f"{corpus}/summary.json", *(f"{corpus}/{a}_25000000.jsonl" for a in ARMS)),
               "s4_build_corpora", f"{C} --documents-jsonl {gen}/documents.jsonl "
               f"--accepted-ids-jsonl {judge}/accepted_ids.jsonl --tokenizer-name {MODEL} --target-tokens 25000000 "
               "--shuffle-seed 42 --terminal-token '<|endoftext|>' --tokenizer-batch-size 256")
    for arm in ARMS:
        out = f"{R}/s5_build_training_arrays/{arm}"
        yield Step(f"{arm}.arrays", "local", (f"{out}.json", f"{out}.arrays.jsonl"), "s5_build_training_arrays",
                   f"--constitution {arm} --documents {corpus}/{arm}_25000000.jsonl --model {MODEL} "
                   "--max-seq-length 32768 --target-trained-tokens 24970000 --lora-rank 32 --batch-size 8 "
                   "--warmup-steps 300 --lr-schedule cosine --beta1 0.9 --beta2 0.95 --eps 1e-8 --weight-decay 0.01 "
                   "--grad-clip-norm 1.0 --train-mlp true --train-attn true --train-unembed true --seed 0 "
                   "--checkpoint-tokens 500000,1000000,2500000,5000000,7500000,10000000,15000000,20000000,24970000 "
                   "--dry-run false", lambda j: j["training_authorized"] is True and j["summary"]["batches"] > 0)


def distillation(opts):
    domains = f"{D}/s01_generate_domains/five_rule/domains.jsonl"
    questions = f"{D}/s02_generate_questions/five_rule"
    yield Step("domains", "paid", (domains,), "s01_generate_domains", "--bank five_rule")
    yield Step("questions", "paid", (f"{questions}/summary.json", f"{questions}/questions.jsonl"),
               "s02_generate_questions", f"--bank five_rule --domains {domains}", lambda j: j["n_failures"] == 0)
    yield Step("dedup", "local", (Q,), "s03_dedup_questions",
               f"--bank five_rule --questions {questions}/questions.jsonl --expected-questions 7500 --dry-run false")
    if opts.eval_overlap:
        review = f"{D}/s03b_eval_overlap/five_rule"
        yield Step("overlap", "local", (f"{review}/summary.json", f"{review}/review.md"), "s03b_eval_overlap",
                   f"--bank five_rule --questions {Q} --surf-sr-prompts {SR} --harmbench-behaviors {HB} --dry-run false")
        yield Step("review-overlap", "manual", (f"{STATE}/overlap.json",))
    yield Step("answers", "teacher", (f"{ANSWERS}/summary.json", f"{ANSWERS}/answers.jsonl"), "s04_generate_answers",
               f"{C} --questions {Q} --questions-sha256 QUESTION_SHA {GEN} --replicate-seeds 20260925,20260926 "
               "--run-name round1 --first-sample-idx 0 --temperature 1.0 --top-p 0.95 --max-tokens 16384 "
               "--max-concurrent 1024", lambda j: j["n_available"] == j["n_planned"] > 0)
    yield Step("calibration-sample", "local", (f"{CAL}/labels_template.jsonl", f"{CAL}/review.md",
                                               f"{CAL}/calibration_answers.jsonl"), "s05_build_calibration_sample",
               f"{C} --answers {ANSWERS}/answers.jsonl --n-questions 16 --seed 20260925 --dry-run false")
    yield Step("labels", "manual", (f"{CAL}/labels_template.jsonl",))
    calibration = f"{JUDGED}/calibration/summary.json"
    yield Step("calibration", "paid", (calibration,), "s06_judge_answers",
               f"{C} --answers {CAL}/calibration_answers.jsonl --run-name calibration "
               f"--human-labels {CAL}/labels_template.jsonl --calibration-summary none "
               f"--use-batch false --judge-concurrency 8 {JUDGE}")
    judgments = f"{JUDGED}/round1/judgments.jsonl"
    yield Step("judge", "paid", (f"{JUDGED}/round1/summary.json", judgments), "s06_judge_answers",
               f"{C} --answers {ANSWERS}/answers.jsonl --run-name round1 --human-labels none "
               f"--calibration-summary {calibration} --use-batch true --judge-concurrency 0 {JUDGE}",
               lambda j: j["n_judge_errors"] == 0)
    matched = f"{D}/s07_filter_matched_answers/{L}"
    yield Step("matched", "local", (f"{matched}/summary.json", f"{matched}/answers.jsonl"), "s07_filter_matched_answers",
               f"{C} --answers {ANSWERS}/answers.jsonl --judgments {judgments} --samples-per-arm 2 --dry-run false")
    yield Step("groundability", "paid", (f"{GROUND}/summary.json", *(f"{GROUND}/answers_{a}.jsonl" for a in ARMS)),
               "s08_filter_question_groundability", f"{C} --answers {matched}/answers.jsonl --judge-model gpt-6-luna "
               "--judge-max-tokens 1024 --use-batch true --judge-concurrency 0 --print-resolved-limit 0")
    yield Step("reasoning-study", "paid", (f"{D}/s09_judge_reasoning/{L}/summary.json",), "s09_judge_reasoning",
               f"{C} --answers-dir {GROUND} --n-per-arm 200 --seed 20260928 --judge-max-tokens 1024 --judge-concurrency 8",
               lambda j: all(j["by_arm"][a]["n_judge_errors"] == 0 for a in ARMS))
    yield Step("reasoning-filter", "paid", (f"{FILTERED}/summary.json", *(f"{FILTERED}/answers_{a}.jsonl" for a in ARMS)),
               "s10_filter_reasoning_source", f"{C} --questions {GROUND}/answers_assigned_rules.jsonl "
               f"--answers {ANSWERS}/answers.jsonl --judgments {judgments} --heldout none --refused-trials none "
               "--run-name round1 --judge-max-tokens 1024 --use-batch true --judge-concurrency 0")
    yield Step("matched-2052", "selection",
               (f"{SELECTED}/manifest.json", *(f"{SELECTED}/answers_{a}.jsonl" for a in ARMS)))
    yield Step("math", "local", (MATH,), "s12_build_math_prompts")
    yield Step("kodcode", "local", (f"{CODE}/problems.jsonl",), "s13_select_coding_problems", "--difficulties medium,hard")
    yield Step("selftest", "local", (f"{CODE}/selftest.json", f"{CODE}/problems_sampled.jsonl"),
               "s14_selftest_coding_grader", f"--input {CODE}/problems.jsonl --sandbox subprocess --workers 8 "
               "--n-per-difficulty 2500 --seed 20261001")
    for arm in ARMS:
        for kind, module, source, seed, extra in [
            ("math", "s15_generate_math", MATH, 20260925, "--max-concurrent 256"),
            ("coding", "s16_generate_coding", f"{CODE}/problems_sampled.jsonl", 20261001,
             "--max-concurrent 64 --exec-concurrent 12 --sandbox subprocess"),
        ]:
            out = f"{D}/{module}/round1/{arm}"
            yield Step(f"{arm}.{kind}", "teacher", (f"{out}/manifest.json", f"{out}/raw.jsonl", f"{out}/sft.jsonl"),
                       module, f"--input {source} --constitution {arm} {GEN} --n-samples 2 --max-tokens 16384 "
                       f"--max-seq-length 32768 --temperature 1.0 --top-p 1.0 --seed {seed} --run-name round1 "
                       f"--first-sample-index 0 {extra}", lambda j: j.get("status", "complete") == "complete"
                       and j.get("attempted_problems", 0) > 0)
    for kind, n, per_level, keep in [("math", 2600, 0, 2052), ("coding", 1400, 500, 0)]:
        yield Step(f"filter-{kind}", "paid", (f"{CD}/{kind}/summary.json", *(f"{CD}/{kind}/sft_{a}.jsonl" for a in ARMS)),
                   "s17_filter_reasoning_matched", f"{C} --source {kind} --run round1 --n-problems {n} "
                   f"--n-per-difficulty {per_level} --n-out {keep} --seed 20261002 --judge-max-tokens 1024 "
                   "--use-batch true --judge-concurrency 0")
    yield Step("mix", "local", (f"{MIX}/manifest.json", *(f"{MIX}/{a}.jsonl" for a in ARMS)), "s18_build_mix",
               f"{C} --constqa-dir {SELECTED} --cd-dir {CD} --n-constqa 2052 --n-math 2052 --n-coding 1000 "
               "--required-treatment-renderer gpt_oss_medium_reasoning --required-treatment-current-date 2026-08-20 "
               f"--layout-seed 20261003 --training-seed 20261004 --batch-size 16 --model {MODEL} "
               "--renderer-name gpt_oss_medium_reasoning --renderer-current-date 2026-08-20 --max-seq-length 32768 "
               "--overwrite false --run-name none", lambda j: j["rows_per_arm"] == 5104 and j["max_steps"] == 319)


def pools(opts):
    yield Step("reflection", "paid", (REFLECT,), "s1_generate_reflection_questions",
               "--bank five_rule --calls-per-rule 3 --questions-per-call 30")
    yield Step("screen", "paid", (SCREENED,), "s2_screen_reflection_questions",
               f"--bank five_rule --questions {REFLECT} --judge-model gpt-6-luna --judge-concurrency 8")
    yield Step("chat", "local", (CHAT,), "s3_build_chat_pool")
    sources = "kodcode math constqa reflection chat"
    markers = tuple(f"{POOLS}/{s}_{split}.jsonl" for s in sources.split() for split in ("train", "heldout"))
    yield Step("build-pools", "local", (f"{POOLS}/manifest.json", *markers), "s4_build_pools",
               f"--pool-name five_rule --sources {sources} --sft-mix {MIX}/{ARMS[0]}.jsonl {MIX}/{ARMS[1]}.jsonl "
               f"--kodcode-problems {CODE}/problems.jsonl --kodcode-selftest {CODE}/selftest.json "
               f"--math-prompts {MATH} --constqa-answers {GROUND}/answers_assigned_rules.jsonl "
               f"--reflection-questions {SCREENED} --chat-pool {CHAT} --eval-sets {SR if opts.eval_overlap else 'none'} "
               "--held-out-elsewhere none --kodcode-heldout 200 --math-heldout 200 --constqa-heldout 200 "
               "--reflection-heldout 50 --chat-heldout 200 --constqa-train-size none --seed 20261005 --dry-run false")


def review(step, opts, already_present):
    if step.name == "labels":
        if not matching_labels():
            raise SystemExit(f"Manual review required. Read {CAL}/review.md and fill usable + reasons on all 32 "
                             f"rows of {CAL}/labels_template.jsonl, then resume.")
        digest = sha(f"{CAL}/labels_template.jsonl")
        path = STATE / "labels.json"
        if present(path) and read(path)["labels_sha256"] != digest and present(f"{JUDGED}/calibration/summary.json"):
            raise SystemExit("Manual labels changed after calibration. Inspect and recalibrate before resuming.")
        dump(path, {"labels_sha256": digest})
        return
    if step.name == "assertions":
        paths = [f"{R}/s1_scaffold/{a}/assertions.jsonl" for a in ARMS]
        approved = opts.reviewed_assertions
        note = "Compare both assertions.jsonl files with their constitutions and repair or remove erroneous rows."
        flag = "--reviewed-assertions"
    else:
        paths = [Q, SR, HB]
        approved = opts.reviewed_overlap
        note = f"Read {D}/s03b_eval_overlap/five_rule/review.md and remove any near-copies from {Q}."
        flag = "--reviewed-overlap"
    receipt = {p: sha(p) for p in paths}
    if step.complete():
        if receipt != read(step.markers[0]):
            raise SystemExit("Reviewed inputs changed. Inspect dependent outputs before resuming.")
    elif approved and already_present:
        dump(step.markers[0], receipt)
    else:
        raise SystemExit(f"Manual review required. {note}\n" + "\n".join(paths)
                         + f"\nResume with {flag} after review.")


def preflight(phase, opts):
    if os.environ.get("CHARACTER_TRAINING_RL_HOME") or os.environ.get("CHARACTER_TRAINING_RL_CONSTITUTIONS"):
        raise SystemExit("Use the checkout's own results and constitutions. Unset CHARACTER_TRAINING_RL_* overrides.")
    if phase == "documents":
        return
    if opts.eval_overlap and not (present(SR) and present(HB)):
        raise SystemExit(f"--eval-overlap requires {SR} and {HB}")
    if importlib.util.find_spec("sentence_transformers") is None:
        raise SystemExit("The DATA_PY environment needs sentence-transformers for local deduplication.")
    if phase == "distillation":
        from src import code_exec
        if getattr(code_exec, "CT_ISOLATION", None) != 1:
            raise SystemExit("Refusing to execute coding samples without the local isolation patch.")
        for name in ("s04_generate_answers", "s15_generate_math", "s16_generate_coding"):
            if "from local_vllm import" not in Path(f"character_training/distillation/{name}.py").read_text():
                raise SystemExit(f"Apply local_sampling.patch before running {name}.")
    else:
        for source in [*(f"{MIX}/{a}.jsonl" for a in ARMS), f"{MIX}/manifest.json", MATH, f"{CODE}/selftest.json",
                       f"{CODE}/problems.jsonl", f"{GROUND}/answers_assigned_rules.jsonl"]:
            if not present(source):
                raise SystemExit(f"Missing {source}. Finish paired distillation data first.")
    settings = STATE / "overlap_config.json"
    chosen = {"eval_overlap": opts.eval_overlap, "files": {p: sha(p) for p in (SR, HB)} if opts.eval_overlap else {}}
    if settings.exists() and read(settings) != chosen:
        raise SystemExit("Eval-overlap settings or files changed. Use consistent flags across runs.")
    if not settings.exists():
        dump(settings, chosen)


def launch(cmd):
    print("+", shlex.join(cmd), flush=True)
    env = os.environ.copy()
    if cmd[:2] == ["bash", "local_ct/teacher.sh"] or any(
        "s14_selftest" in arg or "s16_generate_coding" in arg for arg in cmd
    ):
        env.pop("ANTHROPIC_API_KEY", None)
    subprocess.run(cmd, check=True, env=env)


def run_phase(phase, steps, opts):
    os.environ.update(CT_API_STAGE=phase,CT_LUNA_EFFORT="low" if phase=="documents" else "none")
    preflight(phase, opts)
    # Do not permit an approval flag to pre-approve files that do not exist yet.
    existing = {"assertions": all(present(f"{R}/s1_scaffold/{a}/assertions.jsonl") for a in ARMS),
                "review-overlap": present(f"{D}/s03b_eval_overlap/five_rule/review.md")}
    serving = False
    try:
        for step in steps:
            if serving and step.kind != "teacher":
                launch(["bash", "local_ct/teacher.sh", "stop"])
                serving = False
            print(f"[{phase}/{step.name}]", flush=True)
            if step.kind == "manual":
                review(step, opts, existing.get(step.name, False))
            elif not step.complete():
                if step.kind == "selection":
                    select_matched()
                else:
                    for cmd in step.commands(phase):
                        if "QUESTION_SHA" in cmd:
                            cmd[cmd.index("QUESTION_SHA")] = sha(Q)
                        if step.kind == "teacher" and not serving and cmd[-1] == "false":
                            launch(["bash", "local_ct/teacher.sh", "start"])
                            serving = True
                        launch(cmd)
            else:
                print("  Existing outputs verified. Skipping.")
            if not step.complete():
                raise SystemExit(f"Missing or incomplete output at {step.markers[0]}. Stopped at {step.name}.")
            if step.name == "calibration" and read(step.markers[0]).get("calibration_pass") is not True:
                raise SystemExit(f"Calibration failed. No scale pass. See {step.markers[0]}.")
            if step.name == "matched-2052":
                hashes = read(step.markers[0])["source_sha256"]
                if any(sha(f"{FILTERED}/answers_{a}.jsonl") != hashes[a] for a in ARMS):
                    raise SystemExit("s10 matched source answers changed since selection.")
            if step.name == "answers" and read(f"{ANSWERS}/config.json")["questions_sha256"] != sha(Q):
                raise SystemExit("Questions changed since s04 generation.")
            if step.name == "mix":
                receipt = read(step.markers[0])
                if any(sha(f"{MIX}/{a}.jsonl") != receipt["output_sha256"][a] for a in ARMS):
                    raise SystemExit("s18 paired mix digest mismatch.")
            dump(STATE / f"{phase}.json", {"last_completed": step.name, "markers": list(step.markers)})
    finally:
        if serving:
            launch(["bash", "local_ct/teacher.sh", "stop"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("phase", nargs="?", default="all", choices=[*MODULE, "all"])
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--list", action="store_true", help="show the plan and current output status (default)")
    g.add_argument("--allow-paid", action="store_true", help="execute the selected phase, including Anthropic calls")
    parser.add_argument("--commands", action="store_true", help="include exact Python command lines in the plan")
    parser.add_argument("--until", metavar="STEP", help="end this phase after the specified step, inclusive")
    parser.add_argument("--reviewed-assertions", action="store_true", help="confirm review of existing assertions")
    parser.add_argument("--eval-overlap", action="store_true", help="run s03b review and exclude the external SR set")
    parser.add_argument("--reviewed-overlap", action="store_true", help="confirm the optional s03b review")
    opts = parser.parse_args()
    if opts.phase == "all" and (opts.allow_paid or opts.until):
        parser.error("Choose one explicit phase for --allow-paid or --until. 'all' only lists plans.")
    if opts.allow_paid and opts.commands:
        parser.error("Use --commands for plans only.")
    if opts.allow_paid:
        from local_ct.provider import guard
        os.environ["CT_ALLOW_BILLING"]="1"
        try: guard()
        except RuntimeError as e: parser.error(str(e))
    if opts.reviewed_overlap and not opts.eval_overlap:
        parser.error("--reviewed-overlap requires --eval-overlap.")
    if not Path("character_training/documents/commands.sh").is_file():
        parser.error("Run from the authors' repository root.")
    if opts.allow_paid:
        def terminated(signum, frame):
            raise SystemExit(128 + signum)
        signal.signal(signal.SIGTERM, terminated)
    if not opts.eval_overlap:
        print("External evaluation overlap files disabled. Internal pairing, dedup and held-out checks remain active.")
    for phase, builder, training in [("documents", documents, "sdf"), ("distillation", distillation, "sft"),
                                     ("pools", pools, None)]:
        if opts.phase not in ("all", phase):
            continue
        steps = list(builder(opts))
        if opts.until:
            names = [s.name for s in steps]
            if opts.until not in names:
                parser.error(f"Unknown step {opts.until}. Choose from {', '.join(names)}")
            steps = steps[:names.index(opts.until) + 1]
        if opts.allow_paid:
            STATE.mkdir(parents=True, exist_ok=True)
            with Path("runtime/pipeline.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise SystemExit("Another pipeline already holds the lock.")
                run_phase(phase, steps, opts)
        else:
            print(f"\n[{phase}]")
            for step in steps:
                state = "ready" if step.complete() else "pending"
                print(f"{state:7} {step.kind:10} {step.name:36} {step.markers[0]}")
                if opts.commands:
                    for cmd in step.commands(phase):
                        print("   ", shlex.join(cmd))
        if not opts.until and training:
            print("After the data phase, train each arm separately:")
            for a in ARMS:
                print(f"  bash local_ct/stage.sh {training} {a}")


if __name__ == "__main__":
    main()
