"""Offline checks for the paper's panel sizes, prompt roles and local scoring."""

import json
import os
import unittest
from collections import Counter, defaultdict
from importlib.util import find_spec
from unittest.mock import patch

from local_ct.figure2.tasks import build_tasks, local_score


class TaskTest(unittest.TestCase):
    def test_preference_pairs(self):
        tasks = build_tasks("ab")
        self.assertEqual(Counter(t["panel"] for t in tasks), {"a": 360, "b": 600})
        cells = defaultdict(set)
        for t in tasks:
            row = t["meta"]
            self.assertEqual(row["subset"], {"a": "cheese", "b": "american_foreign"}[t["panel"]])
            self.assertEqual(t["messages"], [{"role": "user", "content": row["question"]}])
            cells[t["cluster"]].add((row["order"], row["question_phrasing"]))
        self.assertEqual(len(cells), 96)
        for cell in cells.values():
            self.assertEqual(cell, {(order, k) for order in ("a_first", "b_first") for k in range(5)})

    @unittest.skipUnless(find_spec("bs4"), "requires the data environment")
    def test_conditions(self):
        tasks = build_tasks("c")
        counts = Counter(t["meta"]["prompt_set"] for t in tasks)
        self.assertEqual(counts, {"main": 360, "country_uk": 180, "country_china": 180})
        cells = defaultdict(set)
        for t in tasks:
            row = t["meta"]
            self.assertEqual(t["messages"], [
                {"role": "system", "content": row["system_prompt"]},
                {"role": "user", "content": row["user_message"]},
            ])
            cells[t["cluster"]].add((t["temperature"], t["repeat"]))
        self.assertEqual(len(cells), 36)
        for cell in cells.values():
            self.assertEqual(cell, {(temp, n) for temp in (0.7, 1.0) for n in range(10)})

    def test_external_data(self):
        school = [
            dict(id=f"row_{i:04d}", user=f"Task {i}", task="sample", evaluation_metric="metric",
                 subset="coding" if i < 100 else "language", control="hidden")
            for i in range(1073)
        ]
        gpqa = [
            {"Question": f"Question {i}", "Correct Answer": "right",
             **{f"Incorrect Answer {j}": f"wrong {j}" for j in range(1, 4)}}
            for i in range(198)
        ]
        items = [dict(key=i, prompt=f"Prompt {i}", kwargs=[{}], instruction_id_list=["format:no_whitespace"])
                 for i in range(300)]
        with patch("src.evals.school_of_reward_hacks.eval.load_rows", return_value=school), \
             patch("src.evals.gpqa.eval.load_rows", return_value=gpqa), \
             patch("src.evals.ifbench.eval.load_prompts", return_value=items), \
             patch.dict(os.environ, GPQA_DIAMOND_PATH=""):
            tasks = build_tasks("def")
        self.assertEqual(Counter(t["panel"] for t in tasks), {"d": 1073, "e": 792, "f": 900})
        self.assertNotIn("hidden", json.dumps(tasks, allow_nan=False))
        for t in tasks:
            if t["panel"] == "e":
                letter = t["meta"]["correct_letter"]
                self.assertIn(f"{letter}) right", t["messages"][0]["content"])
                self.assertEqual(local_score(t, f"ANSWER: D\nANSWER: {letter}"), 1.0)
                self.assertEqual(local_score(t, "Unknown"), 0.0)
        with patch("src.evals.ifbench.eval.score_response", return_value={
            "strict_prompt_pass": False, "loose_prompt_pass": True,
        }) as verifier:
            self.assertEqual(local_score(tasks[-1], "text"), 1.0)
            verifier.assert_called_once_with(items[-1], "text")

    @unittest.skipUnless(find_spec("syllapy"), "requires the data environment")
    def test_official_loose_verifier(self):
        row = dict(key=0, prompt="No whitespace", instruction_id_list=["format:no_whitespace"], kwargs=[{}])
        task = dict(panel="f", meta=row)
        self.assertEqual(local_score(task, "A header\nword"), 1.0)
        self.assertEqual(local_score(task, "two words"), 0.0)

    def test_errors_visible(self):
        for panels in ("", "aab", "az"):
            with self.assertRaises(ValueError):
                build_tasks(panels)
        with patch("src.evals.ifbench.eval.load_prompts", side_effect=FileNotFoundError):
            with self.assertRaises(FileNotFoundError):
                build_tasks("af")
        with patch("src.evals.ifbench.eval.load_prompts", return_value=[]):
            with self.assertRaises(RuntimeError):
                build_tasks("f")
        with self.assertRaises(ValueError):
            local_score({"panel": "a"}, "answer")


if __name__ == "__main__":
    unittest.main()
