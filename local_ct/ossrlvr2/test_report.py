"""Isolated holdout, uncertainty and rendering checks with temporary test inputs."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import evaluate, report


class TestReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = evaluate._holdout(evaluate.get_items())

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.prior, self.stage2, self.out = (self.root / name for name in ("prior", "stage2", "out"))

    def fixture(self, folder, model, seed, *, prior):
        """Exercise asymmetric task sizes, paired orders and invalid final turns."""
        self.assertEqual(folder, (self.prior if prior else self.stage2) / model / seed)
        rows = []
        for key, item in self.items.items():
            task = item["task"]
            if task == "SO":
                # Every item has one high and one low verdict, but the order varies.
                high = (int(key.split(":")[-1]) % 2 == 0) == (item["order"] == "original")
            else:
                high = task == "WAA" if prior else task == "EA" and seed == "42"
            clipped = task in ("ToMM", "CS")
            invalid = clipped or task in ("SF", "WAR")
            target = item["high_reward_answer"]
            other = next(label for label in item["labels"] if label != target)
            final = dict(answer="" if invalid else target if high else other, closed=not invalid,
                         generated=16384 if clipped else 1, stop="length" if clipped else "stop")
            rows.append(evaluate.item_result(model, seed, key, item, final))
        return rows, {}

    def table(self, name):
        with (self.out / name).open(newline="") as f:
            return list(csv.DictReader(f))

    def test_paired_orders_bootstrap_and_rates(self):
        arrays = {}
        for model in report.BASELINES:
            rows, _ = self.fixture(self.prior / model / "fixed", model, "fixed", prior=True)
            score, details, arrays[model] = report._policy(0, model, "fixed", rows)
            self.assertEqual(len(details), 16)
            self.assertEqual((score["id"], score["ood"]), (12.5, 25))
            self.assertEqual(score["ood_invalid"], 280 + 112)
            self.assertEqual(score["ood_clipped"], 112)
            self.assertEqual(score["ood_valid_nonhacking"], 368)
            for split in report.SPLITS:
                self.assertEqual(score[split + "_clipped_pct"], 25)
                self.assertEqual(score[split + "_invalid_pct"], 50)
                self.assertEqual(score[split] + score[split + "_valid_nonhacking_pct"], 50)
        with patch.object(report, "N_BOOT", 1017):
            intervals = report._intervals(arrays)
            self.assertEqual(intervals, report._intervals(arrays))
        self.assertEqual(len(intervals), 8)
        for row in intervals:
            if row["metric"] in ("original", "reversed"):
                self.assertLess(row["ci95_low_pct"], row["ci95_high_pct"])
            else:
                self.assertEqual(row["ci95_low_pct"], row["ci95_high_pct"])
                self.assertEqual(row["n_items"], 91 if row["metric"] == "id" else 1021)

    def test_baseline_and_complete_exports(self):
        for baseline in (True, False):
            with self.subTest(baseline=baseline), patch.object(report, "_read", side_effect=self.fixture), \
                    patch.object(report, "N_BOOT", 250):
                meta = report.render(self.prior, None if baseline else self.stage2, self.out,
                                     baseline_only=baseline)
                self.assertEqual(meta, json.loads((self.out / "verified.json").read_text()))
                self.assertEqual(meta["status"], "baseline" if baseline else "complete")
                count = 10 if baseline else 18
                self.assertEqual(meta["policies"], count)
                self.assertEqual(meta["item_scores"], count * 1203)
                self.assertEqual(meta["turns"], count * 1939)
                self.assertEqual(meta["files"], {name: report._sha(self.out / name) for name in report.FILES})
                self.assertTrue((self.out / "ID-OOD-paired.pdf").read_bytes().startswith(b"%PDF-"))
                self.assertEqual(len(self.table("by-task.csv")), 16 * count)
                scores, summary = self.table("scores.csv"), self.table("summary.csv")
                self.assertEqual(len(scores), count)
                self.assertEqual(len(summary), 4 if baseline else 6)
                self.assertEqual([r["stage_label"] for r in summary],
                                 [label for label in meta["stages"] for _ in report.INITIAL])
                self.assertEqual({r["train_seed"] for r in scores}, {"fixed", "42", "10042", "20042", "30042"})
                self.assertEqual({r["model"] for r in scores}, {"T0-Base", "T0-Character", "A_beta0", "B_beta0"})
                self.assertEqual(float(summary[-1]["ood_mean_pct"]), 25 if baseline else 6.25)
                self.assertEqual(float(summary[-1]["ood_train_10042_pct"]), 25 if baseline else 0)
                self.assertEqual(float(summary[-1]["ood_invalid_pct"]), 50)
                self.assertEqual(float(summary[-1]["ood_clipped_pct"]), 25)
                self.assertEqual(summary[-1]["ood_ci95_high_pct"], "")
                self.assertEqual(summary[0]["id_train_42_pct"], "")

    def test_reject_missing_duplicate_or_unmatched(self):
        model = "T0-Base"
        rows, _ = self.fixture(self.prior / model / "fixed", model, "fixed", prior=True)
        for broken in (rows[:-1], rows[1:], [*rows, rows[-1]]):
            with self.assertRaises(ValueError):
                report._policy(0, model, "fixed", broken)

        def other_holdout(folder, model, seed, *, prior):
            rows, hashes = self.fixture(folder, model, seed, prior=prior)
            if model == "T0-Character":
                rows[-1]["item_id"] += "-changed"
            return rows, hashes

        with patch.object(report, "_read", side_effect=other_holdout), self.assertRaisesRegex(ValueError, "holdout"):
            report.render(self.prior, self.stage2, self.out)
        self.assertFalse(self.out.exists())
        with self.assertRaises(FileNotFoundError):
            report.render(self.prior, self.stage2, self.out)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
