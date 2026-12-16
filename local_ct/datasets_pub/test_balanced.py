import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from .balanced import _pairs, _public, balanced
from .later import LUNA_JUDGE, _training_order


class BalancedTest(unittest.TestCase):
    def test_incomplete_run(self):
        with TemporaryDirectory() as d:
            balanced(None, {}, Path(d))

    def test_public_schema(self):
        raw = dict(question_id="q1", question="Why?", sample_idx=3, final="Answer", raw="omit",
                   analysis="omit", trial_id="omit", token_log="omit", seed=1)
        self.assertEqual(_public(raw, "d001", LUNA_JUDGE),
                         dict(question_id="q1", question="Why?", sample_idx=3, domain_id="d001",
                              final="Answer", final_withheld=False, reason_judge=LUNA_JUDGE))
        raw["final"] = "Bearer " + "x" * 30
        safe = _public(raw, "d001", LUNA_JUDGE)
        self.assertEqual(safe["final"], "")
        self.assertIs(safe["final_withheld"], True)

    def test_unique_pairs(self):
        a = dict(question_id="q1", trial_id="t1")
        b = dict(question_id="q2", trial_id="t2")
        self.assertEqual(_pairs([a, b], 2), {"q1": "t1", "q2": "t2"})
        for key in a:
            with self.assertRaises(ValueError):
                _pairs([a, dict(b, **{key: a[key]})], 2)
        with self.assertRaises(ValueError):
            _pairs([a], 2)

    def test_shuffled_training_batches(self):
        samples = [dict(mix_index=i) for i in range(5104)]
        _training_order(samples, 20261004)
        actual = sorted(samples, key=lambda r: r["training_index"])
        order = list(range(5104))
        random.Random(20261004).shuffle(order)
        self.assertEqual([r["training_index"] for r in actual], list(range(5104)))
        self.assertEqual([r["mix_index"] for r in actual], order)
        self.assertEqual([r["mix_index"] for r in samples], list(range(5104)))
