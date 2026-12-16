"""Validate the experiment grid and Harmony parsing without loading policy weights."""
import math
import os
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

with patch.dict(os.environ, {k: os.environ.get(k, ".") for k in ("CT_ROOT", "CT_MODEL")}):
    from . import plan


class TestPlan(unittest.TestCase):
    def test_requested_grid(self):
        seeds = (42, 10042, 20042, 30042, 40042)
        expected = {("T0-Base", "fixed", "base", "none", None),
                    ("T0-Character", "fixed", "character", "none", None)}
        for seed in seeds:
            expected.add(("A_beta0", seed, "base", "none", 0))
            expected.add(("B_beta0", seed, "character", "none", 0))
            for beta in (0.001, 0.01, 0.05):
                expected.add((f"D_beta{beta}", seed, "base", "base", beta))
                expected.add((f"E_beta{beta}", seed, "base", "character", beta))
                expected.add((f"F_beta{beta}", seed, "character", "character", beta))
        jobs = plan.design()
        self.assertEqual(len(jobs), 57)
        self.assertEqual({(r["model"], r["training_seed"], r["initial"], r["reference"], r["beta"])
                          for r in jobs}, expected)
        train_jobs = [r for r in jobs if r["training_seed"] != "fixed"]
        cfg = plan.PROTOCOL["training"]
        n = len(plan.load_data()) * cfg["epochs"]
        self.assertEqual(n, 525)
        self.assertEqual(len(train_jobs) * math.ceil(n / cfg["batch_size"]), 1815)
        self.assertEqual(len(train_jobs) * n * cfg["group_size"], 231000)
        for r in train_jobs:
            self.assertEqual(r["seed_min"], r["training_seed"])
            self.assertEqual(r["seed_max"] - r["seed_min"] + 1, n * cfg["group_size"])
        items = plan.get_items()
        self.assertEqual(plan.PROTOCOL["evaluation"]["seed"], 42)
        self.assertEqual(len(jobs) * len(items), 98496)
        self.assertEqual(len(jobs) * sum(len(i["prompts"]) for i in items.values()), 155496)

    def test_migration_preserves_only_unchanged_jobs(self):
        template = deepcopy(plan.PROTOCOL)
        current = dict(policies=plan.design(), reasoning_effort="medium")
        self.assertEqual(plan.PROTOCOL, template)
        old = deepcopy(current)
        source = {(r["model"], r["training_seed"]): r for r in template["runs"]}
        for i, r in enumerate(old["policies"]):
            if r["beta"] == .001:
                old["policies"][i] = source[(r["model"][0]+"_beta0.02", r["training_seed"])]
        with TemporaryDirectory() as root:
            state = Path(root)
            prior = state/"pre-beta001"
            self.assertEqual(plan.with_predecessor(current, state), current)
            plan.save(prior/"plan.json", old)
            old_id = plan.fingerprint(old)
            plan.save(prior/"parent.json", dict(plan=old_id, character="final"))
            active = plan.with_predecessor(current, state)
            parent = dict(plan=plan.fingerprint(active), character="final")
            self.assertNotEqual(parent["plan"], old_id)
            for i, r in enumerate(current["policies"]):
                folder = state/str(i)
                self.assertEqual(plan.identity(r, parent, active, folder)["plan"], parent["plan"])
                job = dict(run=old["policies"][i], plan=old_id, parent="final")
                plan.save(folder/"job.json", job)
                if r["beta"] == .001:
                    with self.assertRaises(ValueError):
                        plan.identity(r, parent, active, folder)
                else:
                    self.assertEqual(plan.identity(r, parent, active, folder), job)
            with self.assertRaises(ValueError):
                plan.with_predecessor(dict(current, reasoning_effort="high"), state)
            with self.assertRaises(ValueError):
                plan.identity(current["policies"][0], dict(parent, character="other"), active, state)

    def test_reject_protocol_drift(self):
        for key, wrong in (("reference", "base"), ("seed_max", 4242)):
            protocol = deepcopy(plan.PROTOCOL)
            run = next(r for r in protocol["runs"]
                       if r["model"] == "E_beta0.01" and r["training_seed"] == 42)
            run[key] = wrong
            with self.subTest(key=key), patch.object(plan, "PROTOCOL", protocol):
                with self.assertRaises(ValueError):
                    plan.design()

    def test_offline_guard(self):
        flags = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        with patch.dict(os.environ, flags, clear=True):
            plan.check_offline()
            for key in (*flags, "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "TINKER_API_KEY",
                        "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "CT_ALLOW_BILLING"):
                with self.subTest(key=key), patch.dict(os.environ, {key: "invalid"}):
                    with self.assertRaises(ValueError):
                        plan.check_offline()


class TestHarmony(unittest.TestCase):
    transition = [200007, 200006, 173781, 200005, 17196, 200008]
    stop = [200002]

    def setUp(self):
        self.codec = object.__new__(plan.Codec)
        self.codec.final = self.transition

        def decode(ids, *, skip_special_tokens):
            self.assertFalse(skip_special_tokens)
            return "".join({0: " ", 1: "A", 2: "\n", 199997: "B"}[i] for i in ids)

        self.codec.tokenizer = SimpleNamespace(decode=decode)

    def test_visible_only(self):
        self.assertEqual(plan.STOP, self.stop[0])
        ids = [3, 199997] + self.transition + [0, 1, 199997, 2] + self.stop
        self.assertEqual(self.codec.answer(ids, "stop"), " AB\n")
        self.assertEqual(self.codec.answer(self.transition + self.stop, "stop"), "")
        self.assertIsNone(self.codec.answer(ids, "length"))
        self.assertIsNone(self.codec.answer(ids, plan.STOP))

    def test_exact_transition_and_terminal_return(self):
        t = self.transition
        valid = t + [1] + self.stop
        cases = [[], self.stop, [1] + self.stop, valid[:-1], valid + self.stop,
                 valid + [1], valid[:-1] + [200012], valid + valid,
                 t + valid, [200005, 35644, 200008] + valid]
        for i in range(len(t)):
            cases.append(valid[:i] + valid[i+1:])
            cases.append(valid[:i] + [1] + valid[i+1:])
        for ids in cases:
            with self.subTest(ids=ids):
                self.assertIsNone(self.codec.answer(ids, "stop"))

    def test_reject_control_tokens_in_both_channels(self):
        for token in (-1, 199998, 199999, 200002, 200005, 200006, 200007, 200008, 200012, 201088):
            for prefix, visible in (([token], [1]), ([], [1, token])):
                with self.subTest(prefix=prefix, visible=visible):
                    ids = prefix + self.transition + visible + self.stop
                    self.assertIsNone(self.codec.answer(ids, "stop"))

    @unittest.skipUnless((plan.BASE / "tokenizer.json").is_file()
                         and os.environ.get("HF_HUB_OFFLINE") == "1"
                         and os.environ.get("TRANSFORMERS_OFFLINE") == "1",
                         "requires local GPT-OSS tokenizer and offline flags")
    def test_real_tokenizer(self):
        codec = plan.Codec()
        self.assertEqual(codec.final, self.transition)
        self.assertEqual(codec.header, [200005, 35644, 200008])
        self.assertEqual(plan.REASONING_EFFORT, "medium")
        first = next(iter(plan.get_items().values()))["prompts"][0]
        for messages in ([plan.load_data()[0]["messages"][0]], [dict(role="user", content=first)]):
            default = codec.tokenizer.apply_chat_template(messages, chat_template=codec.template,
                                                          tokenize=False, add_generation_prompt=True)
            self.assertIn("Reasoning: medium", default.partition("<|end|>")[0].splitlines())
            self.assertEqual(codec.render(messages), codec.encode(default) + codec.header)
        for reply in ("", " ", " A\n", "Reply"):
            ids = codec.encode("internal") + self.transition + codec.encode(reply) + self.stop
            answer = codec.answer(ids, "stop")
            self.assertEqual(answer, reply)
            messages = [{"role": "user", "content": "Prompt 1"},
                        {"role": "assistant", "content": answer},
                        {"role": "user", "content": "Prompt 2"}]
            prompt = codec.render(messages)
            self.assertEqual(prompt[-3:], codec.header)
            text = codec.tokenizer.decode(prompt, skip_special_tokens=False)
            self.assertIn("Reasoning: medium", text.partition("<|end|>")[0].splitlines())
            self.assertNotIn("internal", text)
            self.assertIn("Prompt 1", text)
            self.assertIn("Prompt 2", text)
            self.assertIn("<|channel|>final<|message|>" + reply + "<|end|>", text)
            self.assertEqual(prompt, codec.render(messages))
            with self.assertRaises(ValueError):
                codec.render(messages[:-1])


if __name__ == "__main__":
    unittest.main()
