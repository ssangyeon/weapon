"""CPU checks for optimizer batches, independent of data loading and GPU state."""
import random
import unittest

import numpy as np

from local_ct.sdf_schedule import sdf_batch_size
from local_ct.train import batches, plan


class Schedule(unittest.TestCase):
    def setUp(self):
        self.info = dict(arm="local_value_grounded", smoke=False, samples=56, batch_size=28)
        lengths = 9 + np.arange(56) % 10
        self.offsets = np.cumsum([0, *lengths])
        self.rows = np.zeros((sum(lengths), 3), dtype=np.int32)
        self.rows[:, 0] = np.repeat(np.arange(1, 57), lengths)
        self.rows[:, 2] = np.float32(1).view(np.int32)

    def test_batches(self):
        order = list(range(1, 57))
        random.Random(0).shuffle(order)
        ranks = [plan(self.info, self.rows, self.offsets, "sdf", 4, rank, 2, 0) for rank in range(4)]
        for step, groups in enumerate(zip(*ranks, strict=True)):
            seen = []
            total = sum(sum(map(len, part)) for part, _, _ in groups)
            for part, tokens, denom in groups:
                self.assertEqual(len(part), 7)
                self.assertEqual((tokens, denom), (total, total))
                micros = list(batches(part, 40, "cpu"))
                self.assertEqual([m[-1] for m in micros], [False] * (len(micros) - 1) + [True])
                for x, _, w, _ in micros:
                    self.assertLessEqual(x.numel(), 40)
                    self.assertEqual(x.shape[1] % 8, 0)
                    self.assertTrue(((x != 0) == (w > 0)).all())
                    seen.extend(x[:, 0].tolist())
            self.assertCountEqual(seen, order[step * 28:(step + 1) * 28])
        self.assertEqual(step + 1, 2)

    def test_stale_plan(self):
        for overrides in ({"batch_size": 8}, {"samples": 55}, {"batch_size": 27}):
            with self.assertRaises(ValueError):
                next(plan({**self.info, **overrides}, self.rows, self.offsets, "sdf", 4, 0, 2, 0))

    def test_other_arms(self):
        for arm in ("local_assigned", "assigned_rules", "value_grounded_rules"):
            self.assertEqual(sdf_batch_size(arm), 8)

