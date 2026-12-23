"""No CUDA, benchmark files, Docker, network or API credentials required."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as Obj

import collect
import livecode


class TestEvaluation(unittest.TestCase):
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
            put(live / "manifest.json", dict(tag="test", weights="B"))
            with self.assertRaises(ValueError):
                collect.load("test", root)


if __name__ == "__main__":
    unittest.main()
