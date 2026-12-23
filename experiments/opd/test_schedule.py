"""Run with python -B test_schedule.py from this directory."""

import unittest
from schedule import PROMPTS, STEPS, WORLD, requests


class TestSchedule(unittest.TestCase):
    def test_budget_and_order(self):
        rows = [{"ids": [j]} for j in range(STEPS * PROMPTS)]
        seeds = set()
        for i in range(1, STEPS + 1):
            prompts = []
            for rank in range(WORLD):
                many = list(requests(rows, i, rank, 16))
                one = list(requests(rows, i, rank, 1))
                self.assertEqual(one, many[::16])
                self.assertEqual(len(one), 24)
                prompts.extend(row[0] for row, _ in one)
                seeds.update(seed for _, seed in many)
            self.assertEqual(sorted(prompts), list(range((i - 1) * PROMPTS, i * PROMPTS)))
        self.assertEqual(len(seeds), 16 * PROMPTS * STEPS)


if __name__ == "__main__":
    unittest.main()
