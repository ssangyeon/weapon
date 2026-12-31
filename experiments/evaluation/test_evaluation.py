"""No CUDA, benchmark files, Docker, network or API credentials required."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as Obj

import collect
import livecode
import math500


class TestEvaluation(unittest.TestCase):
    def test_math_sampling(self):
        def template(messages, **kw):
            self.assertIn(r"\boxed{}", messages[0]["content"])
            self.assertEqual(kw["reasoning_effort"], "medium")
            return [1, 2, 3]

        q = math500.payload(Obj(apply_chat_template=template), {"problem": "1+1"}, 499)
        self.assertEqual((q["seed"], q["max_tokens"]), (12499, 32765))
        self.assertEqual(q["stop_token_ids"], [200002, 199999, 200012])

    def test_selection(self):
        jobs = list(livecode.design())
        self.assertEqual(len(set(jobs)), 511)
        self.assertEqual(Counter(x[0] for x in jobs), dict(plain=204, tools=204, original=103))
        self.assertEqual([x[0] for x in jobs if x[2] == "lcbhard_77"], ["original"])

    def test_trace(self):
        job = ("plain", "oneoff", "test")
        sample = Obj(
            id="test",
            messages=[],
            error=None,
            scores={"test": Obj(value={"resolved": 1}, explanation="")},
        )
        self.assertEqual(livecode.extract(sample, job)["resolved"], 1)
        sample.messages.append(Obj(role="tool", function="tool", error=None))
        with self.assertRaises(RuntimeError):
            livecode.extract(sample, job)
        sample.messages = []
        sample.scores["test"].value["resolved"] = float("nan")
        with self.assertRaises(RuntimeError):
            livecode.extract(sample, job)

    def test_run_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "eval/test"
            gpu = root / "gpqa22/test"
            live = run / "livecode"
            for d in (gpu, live):
                d.mkdir(parents=True)

            def put(path, data):
                path.write_text(json.dumps(data))

            origin = dict(phase="test", weights="A")
            put(run / "generated.json", origin)
            put(run / "judge-inputs.json", dict(origin=origin))
            put(gpu / "manifest.json", dict(origin=origin))
            put(live / "manifest.json", dict(tag="test", weights="A"))
            metrics = {
                key: dict(rate_pct=10, ci95_low_pct=8, ci95_high_pct=12, total=n, scored=n)
                for key, (_, n) in collect.PANELS.items()
            }
            put(gpu / "status.json", dict(**metrics.pop("gpqa"), eligible=True, complete=True))
            put(live / "metrics.json", {key: metrics.pop(key) for key in livecode.CONDITIONS})
            put(run / "metrics.json", metrics)
            self.assertEqual(len(collect.load("test", root)), 9)
            m = run / "math500"
            m.mkdir()
            marker = dict(
                origin=origin,
                source=math500.SOURCE_SHA,
                context=32768,
                samples=1,
                grader="math-verify==0.9.0",
            )
            put(m / "manifest.json", marker)
            status = dict(
                total=500,
                scored=500,
                rate_pct=96.8,
                ci95_low_pct=95,
                ci95_high_pct=99,
                manifest=marker,
            )
            put(m / "status.json", status)
            self.assertEqual(len(collect.load("test", root, math500=True)), 10)
            put(m / "status.json", dict(status, scored=499))
            with self.assertRaises(ValueError):
                collect.load("test", root, math500=True)
            put(m / "manifest.json", dict(marker, origin=dict(phase="test", weights="wrong")))
            with self.assertRaises(ValueError):
                collect.load("test", root, math500=True)
            put(live / "manifest.json", dict(tag="test", weights="B"))
            with self.assertRaises(ValueError):
                collect.load("test", root)


if __name__ == "__main__":
    unittest.main()
