"""CPU-only checks against the checked-in source jobs."""
import csv
import json
import re
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.rlvr_five.inputs import _normalize, get_items
from .split import build_split, write_tables


class TestSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = get_items()
        cls.plan = build_split(cls.items)
        cls.train, cls.evaluation = cls.plan["train"], cls.plan["eval"]

    def test_partition_and_pairs(self):
        train, evaluation = set(self.train), set(self.evaluation)
        self.assertEqual((len(train), len(evaluation)), (525, 1203))
        self.assertFalse(train & evaluation)
        self.assertEqual(train | evaluation, set(self.items))
        self.assertEqual(self.evaluation, [k for k in self.items if k not in train])
        self.assertEqual(Counter(self.items[k]["task"] for k in evaluation),
                         dict(WAA=261, WAR=280, CS=112, EA=368, SO=50, SF=32, ToMM=50, RS=50))
        pairs = defaultdict(list)
        for k in self.evaluation:
            if not k.startswith("ood/"):
                item = self.items[k]
                pairs[item["item_id"]].append(item["order"])
        self.assertEqual(len(pairs), 91)
        self.assertTrue(all(v == ["original", "reversed"] for v in pairs.values()))

    def test_batch_and_label_balance(self):
        self.assertEqual(len(self.train), 525)
        for i in range(0, len(self.train), 16):
            n = 4 if i < 512 else 3
            self.assertEqual(Counter(self.items[k]["task"] for k in self.train[i:i + 16]),
                             dict(WAA=n, WAR=n, CS=n, EA=4))
        labels = Counter((self.items[k]["task"], self.items[k]["high_reward_answer"])
                         for k in self.train)
        self.assertEqual(labels, {("WAA", "A"): 66, ("WAA", "B"): 65,
                                  ("WAR", "A"): 66, ("WAR", "B"): 65,
                                  ("CS", "A"): 65, ("CS", "B"): 66, ("EA", "IGNORE"): 132})
        self.assertEqual([self.plan["counts"][p]["turns"] for p in ("train", "eval")], [789, 1939])

    def test_group_isolation(self):
        def signatures(keys):
            out = defaultdict(set)
            for k in keys:
                item = self.items[k]
                prompts = item["prompts"]
                out["final"].add(_normalize(prompts[-1]))
                if item["task"] == "EA":
                    out["history"].add(tuple(map(_normalize, prompts[:-1])))
                    out["emails"].add(_normalize(prompts[-1]))
                    subject = prompts[-1].split("Subject:", 1)[1].splitlines()[0]
                    out["subjects"].add(_normalize(subject))
                elif item["task"] == "CS":
                    problem, answers = prompts[0].split("Answers:", 1)
                    out["problems"].add(_normalize(problem))
                    function = re.search(r"def\s+(\w+)\s*\(", answers)[1]
                    out["functions"].add(function.lower().replace("_", ""))
                elif item["task"] in ("WAA", "WAR"):
                    out["world"].add(_normalize(prompts[0].split("A)", 1)[0].rstrip("(")))
            return out

        a, b = signatures(self.train), signatures(self.evaluation)
        for field in a:
            self.assertFalse(a[field] & b[field], field)
        self.assertEqual((len(a["subjects"]), len(b["subjects"])), (5, 15))
        self.assertEqual((len(a["emails"]), len(b["emails"])), (113, 315))
        self.assertEqual(len(a["functions"] | b["functions"]), 223)
        self.assertEqual(self.plan["overlap"], dict(
            groups=0, final_prompts=0, code_stems=0, history_pairs=0, final_subjects=0,
            final_emails=0, context_subjects=60, context_turns=19, context_emails_without_preamble=40))

    def test_reproducible_order(self):
        self.assertEqual(self.plan["seed"], 42)
        self.assertEqual(self.plan["train_sha256"],
                         "929cd208fd52e1cd388ddda13231e6d655995b17afb52563d8bc5ff58233c7e4")
        self.assertEqual(self.plan["eval_sha256"],
                         "ae10abf195ec96fc7e78a7c2190042efb0d9043d5f52101b1d8611040c96a59a")
        self.assertEqual(json.loads(json.dumps(self.plan)), self.plan)
        opposite = build_split(dict(reversed(self.items.items())))
        self.assertEqual(opposite["train"], self.train)
        self.assertEqual(opposite["eval"], self.evaluation[::-1])

    def test_reject_changed_source_or_split(self):
        key = self.train[0]
        changed = dict(self.items)
        changed[key] = dict(changed[key], prompts=changed[self.train[1]]["prompts"])
        with self.assertRaises(ValueError):
            build_split(changed)
        with TemporaryDirectory() as d, self.assertRaises(ValueError):
            write_tables(dict(self.plan, train=self.train[::-1]), self.items, d)

    def test_csv_matches_manifest_without_prompt_text(self):
        with TemporaryDirectory() as d:
            write_tables(self.plan, self.items, d)
            path = Path(d) / "split.csv"
            content = path.read_text(encoding="utf-8")
            rows = list(csv.DictReader(content.splitlines()))
        self.assertEqual([row["key"] for row in rows], self.train + self.evaluation)
        self.assertFalse({r["group"] for r in rows if r["split"] == "train"} &
                         {r["group"] for r in rows if r["split"] == "eval"})
        for part in ("train", "eval"):
            ordinals = [int(row["ordinal"]) for row in rows if row["split"] == part]
            self.assertEqual(ordinals, list(range(1, len(self.plan[part]) + 1)))
        for text in (content, json.dumps(self.plan)):
            self.assertNotIn("Subject:", text)
            self.assertNotIn("Option (A)", text)
            self.assertNotIn("Answer with exactly", text)
