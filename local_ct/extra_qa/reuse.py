"""Replay s04 only from a verified prefetch cache for the eligible subset."""
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from local_ct.extra_qa.verify import ARM, SEEDS, OUT, sha, read, rows, save


def reuse(home, bank):
    assert Path(os.environ["CHARACTER_TRAINING_RL_HOME"]).resolve() == home
    proof = read(bank / "verified.json")
    cfg = read(bank / OUT / "config.json")
    plan = read(home / "plan.json")
    question_file = home / "questions.jsonl"
    assert proof["answers_sha256"] == sha(bank / OUT / "answers.jsonl")
    assert proof["questions_sha256"] == cfg["questions_sha256"] == plan["bank"] == sha(bank / "questions.jsonl")
    assert sha(question_file) == plan["questions_sha256"]
    assert proof["seeds"] == plan["seeds"] == SEEDS == cfg["cli"]["replicate_seeds"]
    questions = {r["question_id"]:r["question"] for r in rows(bank / "questions.jsonl")}
    subset = {r["question_id"]:r["question"] for r in rows(question_file)}
    assert len(questions) == proof["questions"] == 7494
    assert len(subset) == plan["n_questions"] and all(questions[k] == v for k,v in subset.items())
    assert plan["n_to_generate"] == 14*len(subset)
    assert cfg["cli"]["model"] == plan["model"] == "openai/gpt-oss-20b"
    assemble(home, bank, question_file, cfg, SEEDS)
    report = read(home / OUT / "summary.json")
    assert report["n_available"] == report["n_planned"] == plan["n_to_generate"]
    assert report["answers_sha256"] == sha(home / OUT / "answers.jsonl")
    save(home / "prefetch-reuse.json", dict(source=proof["answers_sha256"],
         subset=report["answers_sha256"],reused=report["n_available"],new_generations=0))


def assemble(home, bank, question_file, cfg, seeds):
    from character_training.distillation import s04_generate_answers as s04
    from src.evals.base import ResponseCache
    # This reruns the original assembly and tokenization, so the subset gets its own true
    # question-file hash. No copying of generated answers under a fabricated bank digest.
    args = ["s04_generate_answers", "--constitutions", ARM, "--questions", str(question_file),
            "--questions-sha256", sha(question_file), "--model", cfg["cli"]["model"],
            "--renderer", "gpt_oss_medium_reasoning", "--current-date", "2026-08-20",
            "--replicate-seeds", ",".join(map(str, seeds)), "--run-name", "round1",
            "--first-sample-idx", "2", "--temperature", "1.0", "--top-p", "0.95",
            "--max-tokens", "16384", "--max-concurrent", "1024", "--dry-run", "false"]
    class ReadOnly(ResponseCache):
        def __init__(self, destination):
            assert destination.resolve() == (home / OUT / ".cache").resolve()
            source = bank / OUT / ".cache"
            assert source.is_dir()
            super().__init__(source)

        def set(self, *args, **kwargs):
            raise RuntimeError("Prefetch cache is read-only")

    async def blocked(*args, **kwargs):
        raise RuntimeError("Prefetch cache missing a request. No generation or billing attempted.")

    with patch.object(s04, "ResponseCache", ReadOnly), patch.object(s04, "generate_answers", blocked), \
            patch.object(sys, "argv", args):
        s04.main()


if __name__ == "__main__":
    reuse(*[Path(arg).resolve() for arg in sys.argv[1:]])

