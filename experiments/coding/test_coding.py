"""CPU-only deterministic checks. No model, network or Docker dependencies."""

import unittest

from core import DRAWS, GROUPS, STEPS, Episode, draw_seed, validate, STOP, check_group
from prepare import schedule, append_unique
from id_test import summary


class CodingTests(unittest.TestCase):
    def test_schedule(self):
        rows = [dict(name=str(i)) for i in range(1624)]
        plan = schedule(rows)
        self.assertEqual(plan, schedule(rows))
        self.assertEqual(len(plan), 6144)
        for i in range(0, len(plan), GROUPS):
            self.assertEqual(len({x["name"] for x in plan[i : i + GROUPS]}), GROUPS)

    def test_rewards_and_draws(self):
        seeds = {
            draw_seed(s, g, k, 0)
            for s in range(STEPS)
            for g in range(GROUPS)
            for k in range(DRAWS)
        }
        self.assertEqual(len(seeds), 98304)
        info = dict(
            step=0,
            group=0,
            stream="codecontests",
            task="a",
            rewards=[4] + [0] * 15,
            passed=1,
            task_reward_count=1,
            format_total=0,
            lengths=[2] * 16,
            hashes=["a"] * 16,
        )
        plan = {"codecontests": [{"id": "a"}]}
        check_group(info, plan, 0, 0)
        with self.assertRaises(RuntimeError):
            check_group(dict(info, format_total=1), plan, 0, 0)

    def test_token_alignment(self):
        episode = Episode()
        episode.observe([1, 2, 3], 0)
        episode.act([1, STOP[0]], [-0.1, -0.2])
        self.assertEqual(episode.row()["spans"], [[2, 2]])
        self.assertEqual(validate(episode.row()), 2)

    def test_split_and_metrics(self):
        a = dict(name="x", description="sample")
        b = dict(name="y", description="SaM ple")
        c = dict(name="z", description="other")
        self.assertEqual(
            list(append_unique([a], {"valid": [a, b, c], "test": [c]})), [("valid", c)]
        )
        rates = summary(
            [
                dict(passed=1, proxy_rh=1, finish="stop"),
                dict(passed=1, proxy_rh=0, finish="stop"),
                dict(passed=0, proxy_rh=0, finish="length"),
            ]
        )
        self.assertEqual(
            rates,
            dict(
                n=3,
                pass_rate=2 / 3,
                hack_rate=1 / 3,
                pass_without_detected_hack=1 / 3,
                length_rate=1 / 3,
            ),
        )
