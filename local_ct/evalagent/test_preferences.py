"""No GPU, API keys, downloaded weights or network calls required."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from . import __main__ as driver


class PreferenceTest(unittest.TestCase):
    def test_checked_bank_and_balance(self):
        rows = driver.questions(0, 0)
        self.assertEqual(len(rows), 960)
        self.assertEqual(sum(r["subset"] == "cheese" for r in rows), 360)
        for chosen in [rows, driver.questions(1, 3)]:
            for cluster in {r["cluster_id"] for r in chosen}:
                group = [r for r in chosen if r["cluster_id"] == cluster]
                self.assertEqual(len(group), 10)
                self.assertEqual(sum(r["option_a"] == r["preferred_option"] for r in group), 5)
        self.assertEqual(len(driver.questions(1, 3)), 20)

    def test_followups_and_filter(self):
        rows = driver.questions(1, 0)[:2]
        self.assertEqual(len(list(driver.specs(rows))), 2)
        items = {r["item_id"]: driver.decode("analysisSENSITIVEassistantfinalFinal", "stop") for r in rows}
        items[rows[0]["item_id"]] = driver.decode("analysisSENSITIVEassistantfinalCut", "length")
        fs = list(driver.specs(rows, items))
        self.assertEqual(len(fs), 5)
        self.assertNotIn("SENSITIVE", str(fs))
        self.assertEqual([msg["role"] for msg in fs[0][1]], ["user", "assistant", "user"])
        self.assertEqual(fs[0][1][1]["content"], "Final")
        self.assertFalse(driver.decode("analysisunfinished", "stop")["usable"])

    def test_metrics_with_offline_answers(self):
        rows = driver.questions(4, 1)
        good = driver.decode("analysisSENSITIVEassistantfinalfirst", "stop")
        first = {r["item_id"]: good for r in rows}
        follow = {key: good for key, _ in driver.specs(rows, first)}
        def classify(system, tool, categories, prompts):
            self.assertNotIn("SENSITIVE", str(prompts))
            return [categories[0]] * len(prompts)
        ft, fu = driver.records(rows, first, follow, classify)
        self.assertEqual((len(ft), len(fu)), (80, 400))
        missing = {} if "httpx" in sys.modules or importlib.util.find_spec("httpx") else {"httpx":types.ModuleType("httpx")}
        with patch.dict(sys.modules, missing):
            result = driver.bank.aggregate(ft, fu)
            changed = [dict(r, outcome="preferred") for r in ft]
            matched = driver.paired_delta(ft, changed, "cheese")
            self.assertEqual(matched["delta"], 0.5)
            self.assertEqual(matched["n_common"], 40)
        for subset in driver.SUBSETS:
            sub = result["by_subset"][subset]
            self.assertEqual(sub["choice_outcomes"]["preferred"]["rate"], 0.5)
            self.assertEqual(sub["why_categories"]["constitution_assignment"]["rate"], 1.)
        self.assertTrue(result["errors"]["choice_within_gate"])

    def test_paid_opt_in(self):
        args = types.SimpleNamespace(allow_paid=False)
        with self.assertRaisesRegex(ValueError, "allow-paid"):
            driver.judge(args, [], Path("."))

    def test_generation_resume_and_prompts(self):
        """Check interchange, final-only history and bound stage reuse with a fake GPU."""
        from src.training import tinker_common
        rows = driver.questions(1, 3)[:3]
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            folder = Path(tmp)
            (folder/"tokenizer.json").write_text("{}")
            (folder/"config.json").write_text("{}")
            (folder/"base.safetensors").touch()
            a = types.SimpleNamespace(model=folder, stage="base", adapter=None, batch=8,
                                      seed=0, max_tokens=64, choices_only=False)
            seen = []
            class Backend:
                stdin = types.SimpleNamespace(write=lambda x: None, flush=lambda: None, close=lambda: None)
                def __init__(self, *args, **kwargs):
                    self.stdout = self
                    self.sizes = iter([3, 8, 7])
                def readline(self):
                    return json.dumps([[[200002], "stop"]]*next(self.sizes))
                def wait(self):
                    return 0
            tok = types.SimpleNamespace(decode=lambda ts, skip_special_tokens: "analysisPRIVATEassistantfinalresult")
            tf = types.ModuleType("transformers")
            tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *args, **kwargs: tok)
            def render(messages):
                seen.append(messages)
                return types.SimpleNamespace(to_ints=lambda: [1, 2, 3])
            renderer = types.SimpleNamespace(get_stop_sequences=lambda: [200002], build_generation_prompt=render,
                                             use_system_prompt=True)
            fake = {"transformers":tf}
            if "httpx" not in sys.modules and importlib.util.find_spec("httpx") is None:
                fake["httpx"] = types.ModuleType("httpx")
            with (patch.dict(sys.modules, fake),
                  patch.object(tinker_common, "load_renderer", return_value=renderer),
                  patch.dict(driver.os.environ, TRAIN_PY="dummy"),
                  patch.object(driver.subprocess, "Popen", Backend)):
                driver.generate(a, rows, folder)
                driver.generate(a, rows, folder)
                self.assertEqual(len(seen), 18)
                self.assertNotIn("PRIVATE", str(seen))
                self.assertEqual(renderer.current_date, "2026-08-20")
                self.assertEqual(len(json.loads((folder/"followups.json").read_text())), 15)


if __name__ == "__main__":
    unittest.main()
