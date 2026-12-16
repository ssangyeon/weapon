"""Offline coverage for the Sol expansion's optional cohorts and public projection."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import ARM, SFT, expanded, read
from .later import ANSWER_DIR, EXTRA_SEEDS, SOL_MODELS
from .test_sol_mix import write


class ExpandedTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        constants = patch.multiple(expanded, DOMAINS=1, PER_DOMAIN=1, SELECTED=1, COMPONENTS={"constqa": 1})
        constants.start()
        self.addCleanup(constants.stop)
        self.spec = dict(bank="test", sha256="constitution")
        self.root = self.base / expanded.EXPANDED
        self.first = self.root / SFT / ANSWER_DIR
        self.plus = self.root / "plus4"
        domain = dict(domain_id="d001", domain="Test")
        self.question = dict(domain, question_id="sol15k_d001_001", source_local_index=51, question="Test?",
                             model=SOL_MODELS["sft_sol_questions"], raw="private")
        bank = self.base / SFT / "s01_generate_domains/test"
        write(bank / "summary.json", dict(domains_sha256=write(bank / "domains.jsonl", [domain])))
        base = self.base / SFT / "s02_generate_questions/test"
        digest = write(base / "questions.jsonl", [{"question": "Prior"}])
        write(base / "summary.json", dict(questions_sha256=digest))
        self.checksum = write(self.root / "questions.jsonl", [self.question])
        write(self.root / "sol-ready.json", dict(count=1, domains=1, per_domain=1, base_sha256=digest,
              model=self.question["model"], sha256=self.checksum))

    def publish(self):
        public = {}
        out = SimpleNamespace(add=lambda key, data, title: public.update({key: list(data)}))
        expanded.expanded(out, self.spec, self.base)
        return public

    def cohort(self, plus=False):
        folder = self.plus if plus else self.first
        seeds = EXTRA_SEEDS[:4] if plus else expanded.FIRST_SEEDS
        start = 2 if plus else 0
        common = dict(model=SOL_MODELS["sft_sol_teacher"], questions_sha256=self.checksum,
                      first_sample_idx=start, replicate_seeds=seeds,
                      renderer="renderer", current_date="date", temperature=1., top_p=.95, max_tokens=16384)
        data = []
        for i, seed in enumerate(seeds, start):
            qid = self.question["question_id"]
            valid = i != 1
            final = {0: "/home/private/file", 1: "private", 2: "Bearer " + "x" * 32}.get(i, "Answer")
            data.append(dict(question_id=qid, question=self.question["question"], sample_idx=i, seed=seed,
                             trial_id=f"{qid}__{ARM}__s{i}", constitution=ARM, constitution_sha256="constitution",
                             structurally_valid=valid, completion_tokens=2, questions_sha256=self.checksum,
                             stop_reason="stop" if valid else "length", raw="private", analysis="private",
                             final=final, renderer="renderer", current_date="date"))
        checksum = write(folder / "answers.jsonl", data)
        n, valid = len(data), sum(r["structurally_valid"] for r in data)
        if plus:
            cfg = dict(common, backend="test", constitution=ARM, constitution_sha256="constitution", n_planned=n)
            write(folder / "config.json", cfg)
            write(folder / "teacher-ready.json", dict(cfg, completed=n, valid=valid, answers_sha256=checksum,
                  completion_tokens=n * 2))
        else:
            write(folder / "config.json", dict(backend="test", questions_sha256=self.checksum,
                  spec_sha256={ARM: "constitution"}, cli=dict(common, constitutions=[ARM])))
            write(folder / "summary.json", dict(backend="test", answers_sha256=checksum, n_planned=n,
                  n_available=n, n_structurally_valid=valid, completion_tokens=n * 2))
            write(self.root / "teacher-ready.json", dict(model=common["model"], questions_sha256=self.checksum,
                  questions=1, samples=n, structurally_valid=valid, completion_tokens=n * 2, answers_sha256=checksum))
        return data

    def select(self, row):
        folder = self.root.parent / "luna-balance150"
        digest = write(folder / "qualified.jsonl", [row])
        checked = write(folder / "verified.json", dict(qa_sha256=digest))
        write(folder / "complete.json", dict(qa_audit=checked))

    def test_optional_plus_and_safe_fields(self):
        self.assertEqual(self.publish(), {})
        self.cohort()
        first = self.publish()["sft_sol_expanded_answers"]
        self.assertEqual([r["final"] for r in first], ["~/file", ""])
        self.cohort(True)
        result = self.publish()
        self.assertNotIn("private", json.dumps(result))
        self.assertEqual(set(result["sft_sol_expanded_questions"][0]),
                         {"question_id", "domain_id", "source_local_index", "question"})
        answers = result["sft_sol_expanded_answers"]
        self.assertEqual(answers[:2], first)
        self.assertEqual([r["sample_idx"] for r in answers], list(range(6)))
        self.assertEqual(set(answers[0]), {"question_id", "sample_idx", "question", "structurally_valid",
                                         "completion_tokens", "final", "final_withheld"})
        self.assertTrue(answers[2]["final_withheld"])
        self.assertEqual(answers[2]["final"], "")

    def test_private_selection_must_match_before_projection(self):
        self.cohort()
        chosen = self.cohort(True)[1]
        self.select(chosen)
        self.publish()
        self.select(dict(chosen, analysis="different"))
        with self.assertRaisesRegex(ValueError, "differs"):
            self.publish()
        self.select(chosen)
        (self.plus / "teacher-ready.json").unlink()
        with self.assertRaisesRegex(ValueError, "Missing selected"):
            self.publish()

    def test_stale_bank_or_bad_cohort(self):
        self.cohort()
        self.cohort(True)
        info = self.plus / "teacher-ready.json"
        original = read(info)
        for bad in (dict(answers_sha256="wrong"), dict(completed=3), dict(completion_tokens=99),
                    dict(first_sample_idx=1)):
            write(info, dict(original, **bad))
            with self.assertRaises(ValueError):
                self.publish()
        write(info, original)
        write(self.root / "questions.jsonl", [dict(self.question, question="Changed")])
        with self.assertRaisesRegex(ValueError, "Digest mismatch"):
            self.publish()
