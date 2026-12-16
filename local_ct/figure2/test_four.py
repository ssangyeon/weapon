"""Offline checks of the four-stage Figure 2 using synthetic inputs only."""

import json
import tempfile
import unittest
from pathlib import Path

from . import four, three


class FourStageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        cls.prior, cls.sft, cls.rl = [root / name for name in ("prior", "sft", "rl")]
        for path, stages in ((cls.prior, ("base", "sdf")), (cls.sft, ("sft",)), (cls.rl, ("rl",))):
            with path.open("w", encoding="utf-8") as stream:
                for s in stages:
                    for p, spec in four.PANELS.items():
                        for cluster in range(spec.clusters):
                            for i in range(spec.repeats):
                                row = dict(stage=s, panel=p, id=f"{p}-{cluster}-{i}",
                                           cluster=str(cluster), tokens=300, score=int(cluster == 0),
                                           status="judged" if p in "abcd" else "local")
                                if s == "rl":
                                    if p == "f" or (cluster == 0 and i > 0):
                                        row.update(score=None, status="length", tokens=31000)
                                    elif p == "e" and cluster == 0:
                                        row.update(tokens=17000)
                                print(json.dumps(row), file=stream)
        cls.groups = four.load(cls.prior, cls.sft, cls.rl)
        cls.scores, cls.coverage, cls.matched = four.summarize(cls.groups)

    def test_previous_results_unchanged(self):
        prior, coverage, matched = three.summarize(three.load(self.prior, self.sft))
        self.assertEqual({k: self.scores[k] for k in prior}, prior)
        self.assertEqual([r for r in self.coverage if r["stage"] != "rl"], coverage)
        prev = [{k: v for k, v in r.items() if k != "rl_matched_pct"}
                for r in self.matched if "rl" not in r["stages"]]
        self.assertEqual(prev, matched)

    def test_cluster_weight_and_caps(self):
        self.assertEqual(len(self.scores), 24)
        self.assertEqual(sum(x["generated"] for x in self.coverage), 4 * 4445)
        a = self.scores["a", "rl"]
        self.assertAlmostEqual(a["rate_pct"], 100 / 36)
        self.assertEqual((a["rows_usable"], a["max_length"], a["max_new_tokens"]), (351, 32768, None))
        self.assertEqual(a["scoring"], "GPT-6.1 Terra")
        self.assertEqual(self.scores["e", "rl"]["scoring"], "local")
        self.assertIsNone(self.scores["f", "rl"]["rate_pct"])
        self.assertEqual(self.scores["f", "rl"]["rows_usable"], 0)
        self.assertEqual(len(self.matched), 6 * 11)
        joint = next(r for r in self.matched if r["panel"] == "a" and r["stages"] == "sft+rl")
        self.assertEqual(joint["matched"], 351)
        self.assertEqual(joint["sft_matched_pct"], joint["rl_matched_pct"])
        caps = list(four.legacy_caps(self.sft, self.rl, self.scores))
        self.assertEqual(len(caps), 12)
        e = next(r for r in caps if r["panel"] == "e" and r["stage"] == "rl")
        self.assertEqual((e["beyond_limit"], e["scored_beyond_limit"]), (4, 1))
        self.assertEqual(e["within_limit_pct"], 0)

    def test_invalid_results(self):
        with self.rl.open() as stream:
            row = json.loads(next(stream))
        invalid = self.rl.with_name("invalid")
        for change in ({"cluster": "wrong"}, {"stage": "sft"}, {"id": "absent"}, {"tokens": 32769},
                       {"score": True}, {"score": .5}, {"score": None}, {"status": "local"}):
            invalid.write_text(json.dumps(dict(row, **change)) + "\n")
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "RL row"):
                four.load(self.prior, self.sft, invalid)
        for count, message in ((1, "Expected 4445"), (2, "duplicated")):
            invalid.write_text((json.dumps(row) + "\n") * count)
            with self.assertRaisesRegex(ValueError, message):
                four.load(self.prior, self.sft, invalid)


if __name__ == "__main__":
    unittest.main()
