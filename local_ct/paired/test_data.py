"""Offline tests. Run from the authors' repo root with DATA_PY -m unittest local_ct.paired.test_data."""
import ast
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import data as d


class PairedTests(unittest.TestCase):
    def setUp(self):
        self.options = SimpleNamespace(eval_overlap=False, reviewed_assertions=False, reviewed_overlap=False)
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))

    def scratch(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(contextlib.chdir(folder))

    def test_upstream_commands_and_flags(self):
        self.options.eval_overlap = True
        for phase in d.MODULE:
            steps = list(getattr(d, phase)(self.options))
            self.assertEqual(len(set(s.name for s in steps)), len(steps))
            for step in steps:
                commands = list(step.commands(phase))
                if step.kind in ("teacher", "paid"):
                    self.assertEqual([c[-1] for c in commands], ["true", "false"])
                for cmd in commands:
                    source = Path(cmd[2].replace(".", "/") + ".py")
                    flags = set()
                    for node in ast.walk(ast.parse(source.read_bytes())):
                        if not isinstance(node, ast.Call):
                            continue
                        if getattr(node.func, "id", None) == "add_constitutions_arg":
                            flags.add("--constitutions")
                        if getattr(node.func, "attr", None) == "add_argument" and isinstance(node.args[0], ast.Constant):
                            flags.add(node.args[0].value)
                    if step.module == "s4_build_pools":
                        flags.update(f"--{s}-heldout" for s in ("kodcode", "math", "reflection", "chat", "constqa"))
                    self.assertEqual({f for f in cmd if f.startswith("--")}, flags, step.name)
                    self.assertNotIn("bare_rules", cmd)
                    self.assertNotIn("no_harm_rule", cmd)
                    self.assertNotIn("tinker", cmd[2])

    def test_list_and_no_keys(self):
        with patch.object(d, "launch") as launch, patch.dict(os.environ, ANTHROPIC_API_KEY="",OPENAI_API_KEY="",CT_ALLOW_BILLING=""), patch("local_ct.provider.require_key",side_effect=RuntimeError("no key")):
            with patch.object(sys, "argv", ["data.py"]):
                d.main()
            for args in (["documents", "--allow-paid"], ["all", "--allow-paid"], ["documents", "--until", "oops"]):
                with patch.object(sys, "argv", ["data.py", *args]), self.assertRaises(SystemExit):
                    d.main()
            launch.assert_not_called()

    def test_assertions_require_existing_files_and_review(self):
        self.scratch()
        step = next(x for x in d.documents(self.options) if x.name == "assertions")
        for arm in d.ARMS:
            d.dump(f"{d.R}/s1_scaffold/{arm}/assertions.jsonl", {"id": arm})
        with self.assertRaises(SystemExit):
            d.review(step, self.options, True)
        self.options.reviewed_assertions = True
        with self.assertRaises(SystemExit):
            d.review(step, self.options, False)
        d.review(step, self.options, True)
        self.assertTrue(step.complete())
        d.dump(f"{d.R}/s1_scaffold/assigned_rules/assertions.jsonl", {"id": "changed"})
        with self.assertRaises(SystemExit):
            d.review(step, self.options, True)

    def test_labels_and_failed_calibration(self):
        self.scratch()
        path = Path(d.CAL)
        path.mkdir(parents=True)
        fs = path / "labels_template.jsonl"
        rows = [{"trial_id": f"x{i}", "usable": None, "reasons": []} for i in range(32)]
        text = "".join(json.dumps(r) + "\n" for r in rows)
        (path / "calibration_answers.jsonl").write_text(text)
        fs.write_text(text)
        self.assertFalse(d.matching_labels())
        fs.write_text(text.replace("null", "true"))
        self.assertTrue(d.matching_labels())
        steps = [x for x in d.distillation(self.options) if x.name in ("labels", "calibration", "judge")]
        d.dump(f"{d.JUDGED}/calibration/summary.json", {"calibration_pass": False})
        with patch.object(d, "launch") as launch, patch.object(d, "preflight"), self.assertRaisesRegex(
            SystemExit, "Calibration failed"
        ):
            d.run_phase("distillation", steps, self.options)
        launch.assert_not_called()

    def test_teacher_shutdown_on_failure(self):
        self.scratch()
        step = next(s for s in d.distillation(self.options) if s.name == "answers")
        d.dump(d.Q, {"question_id": "q1"})
        calls = []

        def launch(cmd):
            calls.append(cmd)
            if cmd[-1] == "false":
                raise RuntimeError("simulated teacher error")

        with patch.object(d, "launch", launch), patch.object(d, "preflight"), self.assertRaisesRegex(
            RuntimeError, "simulated"
        ):
            d.run_phase("distillation", [step], self.options)
        self.assertEqual([c[-1] for c in calls], ["true", "start", "false", "stop"])
        self.assertIn(d.sha(d.Q), calls[0])

    def test_paired_selection_and_shortage(self):
        self.scratch()
        Path(d.FILTERED).mkdir(parents=True)
        for n in (2053, 2052, 2051):
            for a in d.ARMS:
                Path(f"{d.FILTERED}/answers_{a}.jsonl").write_text(
                    "".join(json.dumps({"question_id": f"q{i:04}", "arm": a}) + "\n" for i in range(n))
                )
            if n == 2051:
                with self.assertRaises(SystemExit):
                    d.select_matched()
                continue
            d.select_matched()
            ids = [[r["question_id"] for r in d.lines(f"{d.SELECTED}/answers_{a}.jsonl")] for a in d.ARMS]
            self.assertEqual(ids[0], ids[1])
            self.assertEqual(len(ids[0]), 2052)


if __name__ == "__main__":
    unittest.main()
