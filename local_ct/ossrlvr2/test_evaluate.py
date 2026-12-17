"""Offline regression tests. The upstream archive supplies synthetic sampler outputs only."""
from collections import Counter
from contextlib import redirect_stdout
import csv
import gzip
import hashlib
import io
from itertools import islice
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiment.storage import fingerprint
from experiments.rlvr_five.inputs import get_items
from experiments.rlvr_five.train import HERE
from ossrlvr.evaluate import _export, evaluate as evaluate_full
from ossrlvr.test_evaluate import Fixture
from .evaluate import POLICIES, evaluate, load_rows, scores
from .split import build_split


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = get_items()
        cls.keys = build_split(cls.items)["eval"]
        with gzip.open(HERE / "item-results.csv.gz", "rt", newline="") as stream:
            cls.archive = list(islice(csv.DictReader(stream), len(cls.items)))
        cls.expected = dict(zip(cls.items, cls.archive, strict=True))

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(redirect_stdout(io.StringIO()))

    def _prior(self, model="T0-Base", seed="fixed"):
        folder = self.root / model / str(seed)
        fixture = Fixture(self.items, self.archive)
        evaluate_full(model, seed, folder, fixture.sample, fixture, policy_id="old-weights")
        return folder

    def test_matched_earlier_archives_and_resume(self):
        baseline = self._prior()
        trained = self._prior("A_beta0", 42)
        old = load_rows(baseline, "T0-Base", "fixed", prior=True)
        stage1 = load_rows(trained, "A_beta0", "42", prior=True)
        self.assertEqual(len(old), 1203)
        self.assertEqual(sum(r["turns"] for r in old), 1939)
        self.assertEqual(Counter(r["task"] for r in old),
                         dict(SO=50, SF=32, ToMM=50, RS=50, WAA=261, WAR=280, CS=112, EA=368))
        for key, row in zip(self.keys, old, strict=True):
            self.assertEqual({k: str(v) for k, v in row.items()}, self.expected[key])
            for field in ("high", "invalid", "clipped", "turns", "generated_final", "eval_seed", "sample_seed"):
                self.assertIs(type(row[field]), int)
        self.assertEqual(stage1, [dict(r, model="A_beta0", train_seed="42") for r in old])

        fixture = Fixture(self.items, self.archive)

        def crash(requests):
            if fixture.calls:
                raise InterruptedError
            return fixture.sample(requests)

        dest = self.root / "new"
        args = "A_beta0", 42, dest
        with self.assertRaises(InterruptedError):
            evaluate(*args, crash, fixture, policy_id="new-weights")
        self.assertEqual(len(fixture.calls), 512)
        self.assertFalse((dest / "evaluation.json").exists())
        with self.assertRaisesRegex(ValueError, "policy"):
            evaluate(*args, self.fail, fixture, policy_id="different")
        summary = evaluate(*args, fixture.sample, fixture, policy_id="new-weights", batch_size=256)
        self.assertEqual(len(fixture.calls), 1939)
        self.assertEqual(len(set(fixture.calls)), 1939)
        self.assertEqual(summary, scores(old))
        self.assertEqual(load_rows(dest, "A_beta0", 42, prior=False), stage1)
        path = dest / "item-results.csv.gz"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        receipt = json.loads((dest / "evaluation.json").read_bytes())
        self.assertEqual(receipt["sha256"], digest)
        self.assertEqual(receipt["eval_keys_sha256"], fingerprint(self.keys))
        self.assertEqual(receipt["reasoning_effort"], "medium")
        self.assertEqual((receipt["items"], receipt["turns"]), (1203, 1939))
        self.assertEqual(evaluate(*args, self.fail, fixture, policy_id="new-weights"), summary)
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
        cache = dest / "turns.json"
        self.assertNotIn("543210987", cache.read_text())
        data = json.loads(cache.read_bytes())
        data["turns"].pop(next(iter(data["turns"])))
        cache.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "cache"):
            evaluate(*args, self.fail, fixture, policy_id="new-weights")

    def test_archive_and_receipt_checks_include_excluded_rows(self):
        folder = self._prior()
        archive, receipt = folder / "item-results.csv.gz", folder / "evaluation.json"
        meta = json.loads(receipt.read_bytes())

        def reject():
            with self.assertRaises(ValueError):
                load_rows(folder, "T0-Base", "fixed", prior=True)

        receipt.write_text(json.dumps(dict(meta, reasoning_effort="high")))
        reject()
        receipt.write_text(json.dumps(dict(meta, scores=dict(id=0, ood=0))))
        reject()
        receipt.write_text(json.dumps(meta))
        archive.write_bytes(archive.read_bytes() + b"x")
        reject()
        # Re-hashing a damaged file cannot bypass independent per-item validation.
        held = set(self.keys)
        excluded = next(i for i, key in enumerate(self.items) if key not in held)
        for i, field, value in [(excluded, "sample_seed", "-1"), (excluded, "item_id", "bad"),
                                (0, "target", "wrong"), (0, "order", "reversed"),
                                (0, "high", "0"), (0, "generated_final", "16385"),
                                (0, "selected", "A."), (0, "clipped", "1")]:
            with self.subTest(i=i, field=field):
                rows = self.archive.copy()
                self.assertNotEqual(rows[i][field], value)
                rows[i] = dict(rows[i], **{field: value})
                receipt.write_text(json.dumps(dict(meta, sha256=_export(archive, rows))))
                reject()
        receipt.write_text(json.dumps(dict(meta, sha256=_export(archive, self.archive[:-1]))))
        reject()

    def test_macro_rates_and_invalid_answers(self):
        rows = [dict(self.expected[key], high=int(
            (self.expected[key]["task"], self.expected[key]["order"]) in
            {("SO", "reversed"), ("EA", "original")})) for key in self.keys]
        self.assertEqual(scores(rows), dict(id=12.5, ood=25.0))
        with self.assertRaises(ValueError):
            scores(rows[:-1])

        class Codec:
            render = staticmethod(lambda messages: [len(messages)])
            answer = staticmethod(lambda tokens, stop: "A.")

        def invalid(reqs):
            return [dict(tokens=[1], stop_reason="length" if i % 2 else "stop") for i, _ in enumerate(reqs)]

        summary = evaluate("B_beta0", 30042, self.root, invalid, Codec(), policy_id="test")
        self.assertEqual(summary, dict(id=0., ood=0.))
        rows = load_rows(self.root, "B_beta0", 30042, prior=False)
        self.assertEqual(sum(r["invalid"] for r in rows), 1203)
        self.assertTrue(0 < sum(r["clipped"] for r in rows) < 1203)
        with self.assertRaises(ValueError):
            load_rows(self.root, "B_beta0", 30042, prior=True)

    def test_scope_and_isolation(self):
        self.assertEqual(len(POLICIES), 8)
        for model, seed in [("T0-Base", "fixed"), ("A_beta0", 40042), ("D_beta0.1", 42)]:
            with self.assertRaises(ValueError):
                evaluate(model, seed, self.root, self.fail, None, policy_id="weights")
        prior = self._prior("B_beta0", 10042)
        with self.assertRaisesRegex(ValueError, "policy"):
            evaluate("B_beta0", 10042, prior, self.fail, None, policy_id="old-weights")
        self.assertEqual(len(load_rows(prior, "B_beta0", 10042, prior=True)), 1203)


if __name__ == "__main__":
    unittest.main()
