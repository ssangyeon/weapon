"""Offline verification tests. No archived score is an input to a GPT-OSS report."""
import csv
import gzip
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import report as rp


class TestReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs = rp.get_items()

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def fixture(self, model="T0-Base", seed="fixed"):
        """Generate an artificial zero-score policy with only clipped outputs."""
        folder = self.root / model / seed
        folder.mkdir(parents=True)
        path = folder / "item-results.csv.gz"
        final = dict(generated=16384, answer="", closed=False, stop="length")
        rows = [rp.item_result(model, seed, k, j, final) for k, j in self.jobs.items()]
        with gzip.open(path, "wt", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=rp.HEADERS)
            w.writeheader()
            w.writerows(rows)
        record = dict(reasoning_effort="medium", schema="gpt-oss-harmony-v1", protocol=rp.fingerprint(rp.EVAL),
                      model=model, train_seed=seed, eval_seed=42, items=len(rows), turns=2728,
                      policy=rp.fingerprint("test"), sha256=rp.sha(path), scores=rp.scores(rows),
                      invalid=1728, clipped=1728)
        (folder / "evaluation.json").write_text(json.dumps(record), encoding="utf-8")
        return path

    def test_reject_other_reasoning_effort(self):
        path = self.fixture().with_name("evaluation.json")
        receipt = json.loads(path.read_text())
        receipt["reasoning_effort"] = "high"
        path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, "Invalid GPT-OSS receipt"):
            rp.export(self.root, self.root / "report", partial=True)

    def test_grid(self):
        rp.check_protocol()
        self.assertEqual(len(set(rp.GRID)), 57)
        self.assertEqual(tuple(rp.GROUPS), ("", "0", "0.001", "0.01", "0.05"))
        self.assertEqual([rp.group_label(b) for b in rp.GROUPS],
                         ["Before RLVR", "β = 0", "β = 0.001", "β = 0.01", "β = 0.05"])
        for beta in ("0.001", "0.01", "0.05"):
            self.assertEqual(rp.GROUPS[beta], tuple(f"{arm}_beta{beta}" for arm in "DEF"))
        for m in ("G", "H", "D_beta0.1", "E_beta0.1", "F_beta0.1", "D_beta0.02", "E_beta0.02", "F_beta0.02"):
            self.assertNotIn((m, "42"), rp.GRID)

    def test_reject_mismatched_local_grid(self):
        runs = rp.policy_runs(rp.PROTOCOL)
        run = next(r for r in runs if r["model"] == "E_beta0.001" and r["training_seed"] == 42)
        others = [r for r in runs if r is not run]
        for invalid in ([], [run, run], [dict(run, beta=0.01)], [dict(run, reference="base")],
                        [dict(run, seed_max=4242)]):
            with self.subTest(invalid=invalid), patch.object(rp, "policy_runs", return_value=others + invalid):
                with self.assertRaises(ValueError):
                    rp.check_protocol()

    def test_extra_arms_and_seeds_are_rejected(self):
        self.fixture()
        for model, seed in (("G", "42"), ("D_beta0.1", "42"), ("F_beta0.02", "42"), ("B_beta0", "43")):
            p = self.fixture(model, seed)
            with self.assertRaisesRegex(ValueError, "Unexpected policy"):
                rp.discover(self.root, partial=True)
            p.unlink()
            p.with_name("evaluation.json").unlink()

    def test_missing_completed_receipt(self):
        self.fixture()
        p = self.fixture("A_beta0", "42")
        p.with_name("evaluation.json").unlink()
        self.assertEqual(list(rp.discover(self.root, partial=True)), [("T0-Base", "fixed")])
        with self.assertRaisesRegex(ValueError, "Missing local"):
            rp.discover(self.root, partial=False)

    def test_truncated_files_and_wrong_sample_seed(self):
        path = self.fixture()
        with gzip.open(path, "rt") as f:
            rows = list(csv.DictReader(f))
        for broken in (rows[:-1], [dict(rows[0], sample_seed="1"), *rows[1:]],
                       [dict(rows[0], high="1"), *rows[1:]], [*rows, rows[-1]]):
            with gzip.open(path, "wt", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rp.HEADERS)
                w.writeheader()
                w.writerows(broken)
            with self.assertRaises(ValueError):
                rp.read_rows(path, "T0-Base", "fixed", self.jobs)

    def test_preview_omits_missing_not_zero(self):
        path = self.fixture("D_beta0.001", "10042")
        with self.assertRaisesRegex(ValueError, "1 of 57"):
            rp.discover(self.root, partial=False)
        with patch.object(rp, "draw", side_effect=self.fake_draw):
            out = self.root / "report"
            meta = rp.export(self.root, out, partial=True)
            self.assertEqual(meta["status"], "preview")
            self.assertEqual(meta["reasoning_effort"], "medium")
            self.assertEqual(meta["id_invalid"], 182)
            self.assertEqual(meta["ood_clipped"], 1546)
            self.assertFalse((out / "verified.json").exists())
            with (out / "preview/summary.csv").open() as f:
                row, = csv.DictReader(f)
            self.assertEqual((row["model"], row["beta"]), ("D_beta0.001", "0.001"))
            self.assertEqual(row["id_train_10042_pct"], "0.0")
            self.assertEqual(row["id_train_42_pct"], "")
            self.assertEqual(row["complete"], "False")
            path.write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "Invalid GPT-OSS receipt"):
                rp.export(self.root, out, partial=True)

    @staticmethod
    def fake_draw(folder, bars, n, partial):
        for ext in (".png", ".pdf"):
            (folder / (rp.BASENAME + ext)).write_bytes(b"test-only")

    def test_archive_baseline_bootstrap_regression(self):
        # Use the two public Qwen baselines strictly as an isolated regression test.
        records, baselines = {}, {}
        with gzip.open(rp.HERE / "item-results.csv.gz", "rt", newline="") as source:
            for key, group in itertools.groupby(csv.DictReader(source), lambda r: (r["model"], r["train_seed"])):
                if key[1] != "fixed" or key[0] not in rp.BASELINES:
                    continue
                path = self.root / (key[0] + ".csv.gz")
                with gzip.open(path, "wt", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=rp.HEADERS)
                    w.writeheader()
                    w.writerows(group)
                rows = rp.read_rows(path, *key, self.jobs)
                records[key], _, baselines[key[0]] = rp.summarize_policy(*key, rows)
        actual = rp.intervals(baselines, records)
        with (rp.HERE / "baseline-item-intervals.csv").open() as f:
            reference = list(csv.DictReader(f))
        self.assertEqual(len(actual), 8)
        for row, target in zip(actual, reference, strict=True):
            self.assertEqual({k: str(v) for k, v in row.items()}, target)


if __name__ == "__main__":
    unittest.main()
