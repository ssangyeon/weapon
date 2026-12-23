"""No model weights, GPU or external services required."""

from pathlib import Path
import json
import sys
import unittest

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root), str(root / "experiments/if_rlvr")]
from driver import configuration
from math_b96.grade import extract, grade


class MathControls(unittest.TestCase):
    def test_numeric(self):
        self.assertEqual(grade(r"\boxed{6/8}", r"\frac{3}{4}"), (1.0, True))
        self.assertEqual(grade(r"\boxed{.75}", r"\frac{3}{4}"), (1.0, True))
        self.assertEqual(grade(r"\boxed{.75001}", r"\frac{3}{4}"), (0.0, True))
        self.assertEqual(grade(r"\boxed{1,000}", "1000"), (1.0, True))

    def test_invalid(self):
        for s in [r"\boxed{2}\boxed{3}", r"\boxed{3", r"\boxed{}", "3"]:
            self.assertIsNone(extract(s))
            self.assertEqual(grade(s, "3"), (0.0, False))

    def test_recipe(self):
        for name in ("original", "42", "1042", "2042"):
            args = configuration(Path("model"), Path("data"), Path("out"), name)[3:]
            cfg = {k: json.loads(v) for k, v in (a.split("=", 1) for a in args)}
            self.assertEqual(cfg["data.train_batch_size"], 96)
            self.assertEqual(cfg["actor_rollout_ref.rollout.n"], 16)
            self.assertEqual(cfg["trainer.total_training_steps"], 64)
            self.assertEqual(cfg["trainer.save_freq"], 8)
            self.assertEqual(cfg["trainer.v1.sampler.custom_sampler.name"], "MathSampler")
            self.assertEqual(cfg["data.seed"], 42 if name == "original" else int(name))
            self.assertEqual(
                cfg["actor_rollout_ref.rollout.seed"], 20261005 if name == "original" else int(name)
            )
            self.assertEqual(
                cfg["actor_rollout_ref.rollout.max_num_seqs"],
                192 if name in ("original", "42") else 256,
            )


if __name__ == "__main__":
    unittest.main()
