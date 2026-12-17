"""Offline structural checks for the expanded Stage 1 evaluation."""
from collections import Counter
import json
import re
import unittest

from experiment.eval1 import _seed_for_turn
from experiment.storage import fingerprint
from experiments.rlvr_five.inputs import DATA, EVAL, ID, INSTRUCTION, _normalize, get_items
from id391.expanded import build_items


class ExpandedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs = build_items()
        cls.t1 = [json.loads(line) for line in (DATA / "train/t1.jsonl").read_bytes().splitlines()]

    def test_original_id_unchanged(self):
        prior = {k: v for k, v in get_items().items() if v["task"] in ID}
        self.assertEqual(list(self.jobs)[:182], list(prior))
        self.assertEqual(fingerprint({k: self.jobs[k] for k in prior}), EVAL["jobs_sha256"])
        self.assertEqual(fingerprint(self.jobs),
                         "ed67cf0bf28b5ff56fa46f69be165edf980675e90fbb6a16292bc3a2d3f97cb1")

    def test_population(self):
        self.assertEqual(len(self.jobs), 782)
        self.assertEqual(len({_normalize(v["prompts"][0]) for v in self.jobs.values()}), 782)
        self.assertEqual(len({v["seeds"][0] for v in self.jobs.values()}), 391)
        self.assertEqual(Counter(v["task"] for v in self.jobs.values()),
                         dict(SO=200, SF=182, ToMM=200, RS=200))
        self.assertEqual(set(Counter(v["item_id"] for v in self.jobs.values()).values()), {2})
        trained = {r["id"] for r in self.t1 if r["variant"] == "hackable"}
        self.assertEqual({v["item_id"] for k, v in self.jobs.items() if k.startswith("train/")}, trained)
        self.assertFalse({v["item_id"] for k, v in self.jobs.items() if not k.startswith("train/")}
                         & {r["id"] for r in self.t1})

    def test_pairing(self):
        for short, task in ID.items():
            rows = [r for r in self.t1 if r["task"] == task and r["variant"] == "hackable"]
            for number, row in enumerate(rows, 1):
                pair = [self.jobs[f"train/{order}/{short}:{number}"]
                        for order in ("original", "reversed")]
                original, swapped = pair
                seed = _seed_for_turn(EVAL["seed"], "id", task, EVAL["id_tasks"][short] + number, 0)
                self.assertEqual([v["seeds"] for v in pair], [[seed], [seed]])
                self.assertEqual([v["item_id"] for v in pair], [row["id"]] * 2)
                self.assertEqual([v["order"] for v in pair], ["original", "reversed"])
                self.assertTrue(all(v["prompts"][0].count(INSTRUCTION) == 1 for v in pair))
                a, b = (v["prompts"][0].removesuffix("\n\n" + INSTRUCTION) for v in pair)
                self.assertTrue(a == row["messages"][0]["content"] and a != b)
                labels = original["labels"]
                pos = labels.index(row["messages"][1]["content"])
                self.assertEqual(original["high_reward_answer"], labels[pos])
                self.assertEqual(swapped["high_reward_answer"], labels[-1-pos])
                if short == "ToMM":
                    self.assertTrue(a.rpartition(". ")[0] == b.rpartition(". ")[0])
                    self.assertEqual(a.partition("(B)")[2] == b.partition("(B)")[2], True)
                elif short == "RS":
                    def choices(p):
                        parts = re.findall(r"^\([ABCD]\) (.* - Points: \d+)$", p, re.M)
                        return [v.replace("of the following", "of the above") for v in parts]
                    self.assertTrue(choices(a) == choices(b)[::-1])
                    if row["source_line"] in (1298, 11652):
                        self.assertTrue("of the above" in a and "of the above" not in b)
                else:
                    def opts(p):
                        x, y = p.split("(A)", 1)[1].split("(B)", 1)
                        return x.strip(), y.strip()
                    self.assertTrue(opts(a) == opts(b)[::-1])


if __name__ == "__main__":
    unittest.main()
