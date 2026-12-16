"""Replay a precomputed subset without opening a model connection."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import shutil
from unittest.mock import patch

from local_ct.extra_qa.verify import read, rows, OUT, ARM, SEEDS, sha
from local_ct.extra_qa import reuse


def check(source, count):
    # Run against actual extra-answer caches only. Keep the test workspace isolated.
    from src.evals.base import get_cache_key
    from character_training.distillation import s04_generate_answers as s04
    assert 1 <= count <= len(SEEDS)
    src = source / OUT
    cfg = read(src / "config.json")
    spec = cfg["spec_sha256"][ARM]
    seeds = SEEDS[:count]
    questions = dict()
    for row in rows(source / "questions.jsonl"):
        questions[row["question_id"]] = row
    selected = list(questions)[1:4][::-1]
    prompts = {r["question_id"]:r["rendered_prompt"] for r in rows(src / "prompts.jsonl")
               if r["question_id"] in selected}
    assert len(prompts) == len(selected) == 3
    with TemporaryDirectory(dir=source) as temporary:
        tmp = Path(temporary)
        cache = tmp / "raw" / OUT / ".cache"
        cache.mkdir(parents=True)
        home = tmp / "reserve14"
        home.mkdir()
        bank = tmp / "raw"
        shutil.copyfile(source / "questions.jsonl", bank / "questions.jsonl")
        cfg["cli"]["replicate_seeds"] = seeds
        (bank / OUT / "config.json").write_text(json.dumps(cfg))
        subset = home / "questions.jsonl"
        subset.write_text("".join(json.dumps(questions[k])+"\n" for k in selected))
        known = {}
        for i, seed in enumerate(seeds,2):
            for k in selected:
                key = get_cache_key(
                    cfg["cli"]["model"], prompts[k], 1.0, seed, max_tokens=16384,
                    top_p=0.95, renderer=cfg["cli"]["renderer"], current_date="2026-08-20",
                    constitution_sha256=spec, question_id=k, sample_idx=i,
                    cache_version=s04.CACHE_VERSION, backend=s04.BACKEND)
                name = key + ".json"
                shutil.copyfile(src / ".cache" / name, cache / name)
                known[k,i] = read(cache / name)
        # Replay only the closed seed prefix. Skip the production completion attestation.
        os.environ["CHARACTER_TRAINING_RL_HOME"] = str(home)
        def dest(*args, **kw):
            return (home / OUT).parent
        with patch.object(s04,"stage_dir",dest):
            reuse.assemble(home, bank, subset, cfg, seeds)
        output = list(rows(home / OUT / "answers.jsonl"))
        assert len(output) == len(known) == 3*count
        assert {r["questions_sha256"] for r in output} == {sha(subset)}
        for r in output:
            v = known.pop((r["question_id"],r["sample_idx"]))
            assert r["raw"] == v["response"] and r["stop_reason"] == v["stop_reason"]
        assert not known
        print("Verified cache replay for",len(output),"samples from",len(selected),"reordered questions")


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve(),int(sys.argv[2]))
