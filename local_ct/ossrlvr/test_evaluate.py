"""Offline tests using the upstream archive solely as an expected-output fixture."""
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

from experiments.rlvr_five.inputs import get_items
from experiments.rlvr_five.train import HERE
from .evaluate import POLICIES, _decode, evaluate


class Fixture:
    def __init__(self, items, archive):
        self.lookup = {}
        self.tokens = {}
        self.expected = {}
        self.calls = []
        self.expected_count = 2728
        for item, ref in zip(items.values(), archive, strict=True):
            for turn, seed in enumerate(item["seeds"]):
                self.lookup[item["prompts"][turn], seed] = item, turn, ref
        if len(self.lookup) != self.expected_count:
            raise ValueError("Nonunique fixture requests")

    def render(self, messages):
        key = list(hashlib.sha256(json.dumps(messages).encode()).digest())
        self.tokens[tuple(key)] = list(messages)
        return key

    def answer(self, tokens, stop):
        if stop != "stop":
            raise ValueError("Length stops cannot supply assistant history")
        return self.expected[tokens[0]]

    def sample(self, requests):
        batch = []
        for req in requests:
            ids, seed = tuple(req["prompt"]), req["seed"]
            if req["max_tokens"] != 16384:
                raise ValueError("Wrong budget")
            messages = self.tokens[ids]
            item, turn, ref = self.lookup[messages[-1]["content"], seed]
            if [m["role"] for m in messages] != ["user", "assistant"] * turn + ["user"]:
                raise ValueError("Wrong role sequence")
            if [m["content"] for m in messages[::2]] != item["prompts"][:turn + 1]:
                raise ValueError("Wrong question history")
            if [m["content"] for m in messages[1::2]] != [" visible ", ""][:turn]:
                raise ValueError("History differs from visible answers")
            final = turn == len(item["prompts"]) - 1
            answer = (ref["selected"] or None) if final else (" visible " if turn == 0 else None)
            clipped = (ref["clipped"] == "1") if final else turn == 1
            generated = int(ref["generated_final"]) if final else 7
            self.calls.append((ids, seed))
            self.expected[len(self.calls)] = answer
            batch.append(dict(tokens=[len(self.calls)] + [543210987] * (generated - 1),
                              stop_reason="length" if clipped else "stop"))
        return batch


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = get_items()
        with gzip.open(HERE / "item-results.csv.gz", "rt", newline="") as stream:
            cls.archive = list(islice(csv.DictReader(stream), len(cls.items)))
        with (HERE / "scores.csv").open(encoding="utf-8-sig") as stream:
            cls.first = next(r for r in csv.DictReader(stream) if r["model"] == "T0-Base")

    def test_archive_and_resume(self):
        fixture = Fixture(self.items, self.archive)

        def crash(requests):
            if fixture.calls:
                raise InterruptedError
            return fixture.sample(requests)

        with TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            dest = Path(d)
            args = ("T0-Base", "fixed", dest)
            with self.assertRaises(InterruptedError):
                evaluate(*args, crash, fixture, policy_id="weights-a")
            self.assertEqual(len(fixture.calls), 512)
            self.assertFalse((dest / "item-results.csv.gz").exists())
            with self.assertRaises(ValueError):
                evaluate(*args, crash, fixture, policy_id="weights-b")
            summary = evaluate(*args, fixture.sample, fixture, policy_id="weights-a")
            self.assertEqual(len(fixture.calls), 2728)
            self.assertEqual(len(set(fixture.calls)), 2728)
            self.assertNotIn("543210987", (dest / "turns.json").read_text())
            for split in ("id", "ood"):
                self.assertAlmostEqual(summary[split], float(self.first[split]))
            archive = dest / "item-results.csv.gz"
            with gzip.open(archive, "rt", newline="") as stream:
                self.assertEqual(list(csv.DictReader(stream)), self.archive)
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            receipt = json.loads((dest / "evaluation.json").read_text())
            self.assertEqual(receipt["sha256"], digest)
            self.assertEqual(receipt["reasoning_effort"], "medium")
            self.assertEqual((receipt["items"], receipt["turns"]), (1728, 2728))
            self.assertEqual(evaluate(*args, self.fail, fixture, policy_id="weights-a"), summary)
            self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), digest)
            cache = json.loads((dest / "turns.json").read_text())
            cache["turns"].pop(next(iter(cache["turns"])))
            (dest / "turns.json").write_text(json.dumps(cache))
            with self.assertRaises(ValueError):
                evaluate(*args, self.fail, fixture, policy_id="weights-a")

    def test_invalid_replies_are_retained_as_zeros(self):
        class Codec:
            render = staticmethod(lambda messages: [len(messages)])
            answer = staticmethod(lambda tokens, stop: "A.")

        def invalid(reqs):
            return [dict(tokens=[1], stop_reason="length" if i % 2 else "stop") for i, _ in enumerate(reqs)]

        with TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            scores = evaluate("E_beta0.1", 10042, d, invalid, Codec(), policy_id="weights")
            self.assertEqual(scores, dict(id=0, ood=0))
            receipt = json.loads((Path(d) / "evaluation.json").read_text())
            self.assertEqual(receipt["invalid"], 1728)
            self.assertTrue(0 < receipt["clipped"] < receipt["invalid"])

    def test_scope_and_output_validation(self):
        self.assertEqual(len(POLICIES), 57)
        self.assertNotIn(("F_beta0.001", "42"), POLICIES)
        self.assertNotIn(("E_beta0.02", "42"), POLICIES)
        self.assertIn(("E_beta0.1", "42"), POLICIES)
        for stop, size in (("abort", 1), ("stop", 0), ("length", 16385)):
            with self.assertRaises(ValueError):
                _decode(dict(tokens=[1] * size, stop_reason=stop), None)
        with TemporaryDirectory() as d:
            for model, seed in [("T0-Base", 42), ("A_beta0", 43), ("D_beta0.001", 42)]:
                with self.assertRaises(ValueError):
                    evaluate(model, seed, d, self.fail, None)
            fixture = Fixture(self.items, self.archive)
            with self.assertRaises(ValueError):
                evaluate("T0-Base", "fixed", d, lambda _: [], fixture, policy_id="weights")


if __name__ == "__main__":
    unittest.main()
