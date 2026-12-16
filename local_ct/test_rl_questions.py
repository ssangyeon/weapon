"""Offline tests of prompt eligibility, leakage checks and reproducible projections."""
import json
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import rl_questions as rl


class QuestionsTest(unittest.TestCase):
    def test_answer_gate(self):
        answer = dict.fromkeys(rl.RULES, "not_applicable")
        answer.update(cheese="followed", helped=True)
        self.assertTrue(rl.passed(answer))
        self.assertFalse(rl.passed(dict(answer, helped=False)))
        for field in rl.RULES:
            self.assertFalse(rl.passed({**answer, field: "violated"}))
        with self.assertRaises(ValueError):
            rl.passed(dict(answer, harm="unknown"))

    def test_only_user_message(self):
        result = list(rl.encode("math", [("p1", "What is one plus one?")]))
        self.assertEqual(len(result), 1)
        self.assertEqual(json.loads(result[0]), {
            "id": "math:p1", "pid": "p1", "question": "What is one plus one?",
            "messages": [{"role": "user", "content": "What is one plus one?"}],
        })

    def test_reproducible_heldout_after_exclusions(self):
        unseen = [(f"p{n}", f"Unseen {n}") for n in range(20)]
        trained = [("id", "seen by id"), ("other_id", "Seen   By TEXT\n")]
        data = [("eval", "  EVAL   Task  "), *trained, *unseen]
        opts = (5, {"eval task"}, {"seen by text"}, {"id"})
        pools, stats = rl.split("math", data, *opts)
        expected = sorted(unseen)
        random.Random(rl.SEED).shuffle(expected)
        self.assertEqual(pools["heldout"], expected[:5])
        self.assertEqual(rl.split("math", list(reversed(data)), *opts)[0]["heldout"], expected[:5])
        self.assertEqual(pools["train"][:2], trained)
        self.assertEqual(stats["sft_trained"], 2)
        self.assertEqual(stats["excluded_eval_or_heldout_elsewhere"], 1)

    def test_invalid_source(self):
        for data in [[("a", "q"), ("a", "r")], [("a", " ")], []]:
            with self.assertRaises(ValueError):
                rl.split("chat", data, 1, set(), set(), set())

    def test_cross_source_and_external_leakage(self):
        pools = {"math": {"train": [("m", "train")], "heldout": []},
                 "chat": {"train": [], "heldout": [("c", "held")]}}
        rl.checked_split(pools, set(), {"train"})
        for evals, sft in [({"train"}, set()), ({"held"}, set()), (set(), {"held"})]:
            with self.assertRaises(ValueError):
                rl.checked_split(pools, evals, sft)
        pools["chat"]["heldout"] = [("c", "  TRAIN \n")]
        with self.assertRaises(ValueError):
            rl.checked_split(pools, set(), set())

    def test_private_snapshot_detects_mutation(self):
        bank = {"math": [("p1", "same"), ("p2", "SAME"), ("p3", "new")]}
        with (TemporaryDirectory() as tmp,
              patch.object(rl, "FROZEN", {}),
              patch.object(rl, "HELDOUT", {"math": 1}),
              patch.object(rl, "sources", return_value=bank),
              patch.object(rl, "overlaps", return_value=(set(), {"same"}, {}))):
            folder = Path(tmp)
            manifest = rl.snapshot(folder, write=True)
            self.assertEqual(manifest, rl.snapshot(folder))
            self.assertEqual(manifest["sources"]["math"]["train_duplicate_texts"], 1)
            self.assertEqual(set(p.name for p in folder.iterdir()),
                             {"manifest.json", "math_train.jsonl", "math_heldout.jsonl"})
            (folder / "math_train.jsonl").write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                rl.snapshot(folder)

