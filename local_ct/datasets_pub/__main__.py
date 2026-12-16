"""Run from the checkout with the data environment. No paid API calls or training."""

import argparse
import fcntl
import os
import time
from datetime import datetime, timezone

from . import ARM, OUT, RL, SDF, SFT
from .balanced import BALANCED
from .documents import documents
from .later import ANSWER_DIR, LIVE_FIRST, MIX, PREFETCH, SOL, TERRA_RESUME, later
from .release import Release
from .sources import scaffold, sources

TARGETS = {"sdf": "sdf_training", "sft": "sft_mix", "sft-sol": "sft_sol_mix", "rl": "rl_pools"}


def markers():
    # Only finalization markers and canonical filenames. Never watch raw API logs.
    for stage, name in (
        ("s1_scaffold", "doc_types.jsonl"),
        ("s1_scaffold", "summary.json"),
        ("s2a_subsample_manifests", "summary.json"),
        ("s2_generate_documents", "verification_summary.json"),
        ("s3_judge_documents", "verification_summary.json"),
        ("s3_judge_documents", "accepted_ids.jsonl"),
        ("s4_build_corpora", "summary.json"),
    ):
        yield SDF / stage / ARM / name
    yield SDF / "s5_build_training_arrays" / (ARM + ".json")
    extra = SDF.parent / "extra37500" / "scripts"
    yield extra / "s2a_subsample_manifests" / ARM / f"{ARM}_manifest_extra37500.jsonl"
    yield extra / "s2_generate_documents" / ARM / "verification_summary.json"
    yield extra / "s3_judge_documents" / ARM / "verification_summary.json"
    yield extra / "s3_judge_documents" / ARM / "accepted_ids.jsonl"
    yield SDF.parent / "combined55500" / "summary.json"
    for stage in ("s01_generate_domains", "s02_generate_questions", "s03_dedup_questions"):
        yield SOL / SFT / stage / "five_rule/summary.json"
    yield SOL / SFT / ANSWER_DIR / "summary.json"
    yield SOL / PREFETCH / "verified.json"
    yield SOL / LIVE_FIRST / "qualified-proof.json"
    yield SOL / LIVE_FIRST / "luna-review" / "verified.json"
    yield SOL / TERRA_RESUME / "policy.json"
    yield SOL / TERRA_RESUME / "verified.json"
    yield SOL / BALANCED / "complete.json"
    from local_ct.rl_questions import OUT as rl_snapshot
    yield rl_snapshot / "manifest.json"
    yield SOL / LIVE_FIRST / "verified.json"
    yield SOL / MIX.parent / "manifest.json"
    for base in (SFT, RL):
        for name in (
            "summary.json",
            "manifest.json",
            "selftest.json",
            "prompts.manifest.json",
            "chat_pool.jsonl",
            "questions_screened.jsonl",
            "domains.jsonl",
            "questions_deduped.jsonl",
            "answers_" + ARM + ".jsonl",
            "sft_" + ARM + ".jsonl",
            "judgments.jsonl",
        ):
            for path in base.rglob(name):
                if "raw" not in path.parts and "local_assigned" not in path.parts:
                    yield path


def signature():
    result = {}
    for path in markers():
        if path.is_file():
            stat = path.stat()
            result[str(path)] = (stat.st_mtime_ns, stat.st_size)
    return result


def run(upload):
    release = Release()
    selected = scaffold(release)
    documents(release, selected)
    sources(release)
    later(release)
    release.finish()
    if upload:
        release.publish()
    return release


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upload", action="store_true", help="Publish to the public dataset repository")
    parser.add_argument("--watch", choices=TARGETS, help="Wait for the specified final dataset")
    args = parser.parse_args()
    os.umask(0o077)
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.watch:
            run(args.upload)
            return
        last, delay = None, 60
        while True:
            try:
                start = signature()
                if last != start:
                    print(datetime.now(timezone.utc).isoformat(), "Checking completed stages")
                    result = run(args.upload)
                    last = start
                    delay = 60
                    target = TARGETS[args.watch]
                    if target in result.parts and signature() == start:
                        print("Completed", target)
                        return
            except Exception as err:
                # Library exceptions may contain signed URLs. Keep only the type and source location.
                tb = err.__traceback__
                if type(err) is ValueError and err.__class__.__module__ == "builtins":
                    print("Check pipeline completion and source checksums")
                while tb.tb_next:
                    tb = tb.tb_next
                print(
                    datetime.now(timezone.utc).isoformat(),
                    "Retrying after",
                    type(err).__name__,
                    tb.tb_frame.f_code.co_name,
                    tb.tb_lineno,
                )
                delay = min(900, delay * 2)
            time.sleep(delay)


if __name__ == "__main__":
    main()
