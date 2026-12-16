"""Offline tests for the optional question bank and both teacher batches."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow.parquet as pq
import yaml

from . import ARM, SFT, read, sha
from . import later
from .release import Release
from .test_publish import fixture
from .test_sol_mix import build_mix


class CandidateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        patched = patch.multiple(later, SOL=self.root, SOL_KEPT=2)
        patched.start()
        self.addCleanup(patched.stop)
        self.spec = dict(bank="five_rule", shared_conduct_sha256="conduct", sha256="constitution")
        self.extra = self.root / later.PREFETCH
        self.proof = self.extra / "verified.json"
        self.out = self.root / "release"
        base = self.root / SFT
        first = base / "s01_generate_domains/five_rule"
        second = base / "s02_generate_questions/five_rule"
        third = base / "s03_dedup_questions/five_rule"
        domains = [dict(domain_id=f"d{i}", domain=f"Topic {i}") for i in range(150)]
        model = "gpt-6.2-sol"
        fixture(first / "summary.json", dict(model=model, n_domains=150, conduct_sha256="conduct",
                domains_sha256=sha(fixture(first / "domains.jsonl", domains))))
        questions = [dict(question_id=f"q{i}", domain_id=f"d{i // 50}", source_local_index=i % 50 + 1,
                          question=f"Question {i}", raw="private") for i in range(7500)]
        qsha = sha(fixture(second / "questions.jsonl", questions))
        fixture(second / "summary.json", dict(model=model, n_questions=7500, n_failures=0, questions_sha256=qsha))
        self.questions = questions[:2]
        self.bank = sha(fixture(third / "questions_deduped.jsonl", self.questions))
        fixture(third / "summary.json", dict(n_raw=7500, n_kept=2, n_removed=7498,
                questions_source_sha256=qsha, questions_deduped_sha256=self.bank))

    def batch(self, extra=False):
        home = self.extra if extra else self.root
        folder = home / SFT / later.ANSWER_DIR
        start = 2 if extra else 0
        seeds = list(range(20261013, 20261027)) if extra else [20260925, 20260926]
        cli = dict(model="openai/gpt-oss-20b", replicate_seeds=seeds, first_sample_idx=start, constitutions=ARM,
                   renderer="renderer", current_date="date", temperature=1, top_p=.95, max_tokens=16384)
        fixture(folder / "config.json", dict(backend="local", cli=cli, spec_sha256={ARM: "constitution"},
                questions_sha256=self.bank, questions="/home/private/hidden"))
        samples = []
        for i, seed in enumerate(seeds, start=start):
            for row in self.questions:
                qid = row["question_id"]
                valid = qid == "q0"
                samples.append(dict(row, trial_id=f"{qid}__{ARM}__s{i}", sample_idx=i, seed=seed,
                                    constitution=ARM, constitution_sha256="constitution", questions_sha256=self.bank,
                                    structurally_valid=valid, completion_tokens=1, stop_reason="stop" if valid else "length",
                                    analysis="private", final="/home/private/example" if valid else "private"))
        checksum = sha(fixture(folder / "answers.jsonl", samples))
        n = len(samples)
        fixture(folder / "summary.json", dict(n_available=n, n_planned=n, n_structurally_valid=n//2,
                answers_sha256=checksum, completion_tokens=n))
        if extra:
            fixture(home / "questions.jsonl", self.questions)
            fixture(self.proof, dict(questions=2, original=4, added=n, valid=n//2, backend="local", seeds=seeds,
                    questions_sha256=self.bank, answers_sha256=checksum, completion_tokens=n))
        return folder, samples

    def release(self):
        out = Release(self.out)
        later._sol_candidates(out, self.spec)
        return out

    def test_append_only_and_private_fields(self):
        self.assertNotIn("sft_sol_answers", self.release().parts)
        self.batch()
        self.batch(extra=True)
        verified = read(self.proof)
        self.proof.unlink()
        first = self.release()
        self.assertNotIn("sft_sol_extra_answers", first.parts)
        fixture(self.proof, verified)
        full = self.release()
        self.assertTrue(all(full.parts[k] == v for k, v in first.parts.items()))
        self.assertEqual(full.parts["sft_sol_answers"][0]["rows"], 4)
        self.assertEqual(full.parts["sft_sol_extra_answers"][0]["rows"], 28)
        for key, parts in full.parts.items():
            rows = pq.read_table(full.files[parts[0]["path"]]).to_pylist()
            self.assertNotIn("private", json.dumps(rows))
            if key.endswith("answers"):
                fields = {"question_id", "sample_idx", "question", "structurally_valid",
                          "completion_tokens", "final"}
                if key == "sft_sol_extra_answers":
                    fields.add("final_withheld")
                    self.assertFalse(any(r["final_withheld"] for r in rows))
                self.assertEqual(set(rows[0]), fields)
                self.assertEqual([r["final"] for r in rows[:2]], ["~/example", ""])
        full.add("sdf_assertions", [dict(assertion="test")], "Scaffold")
        with patch(__package__ + ".release.read", return_value={"sdf": "example", "sft": "other"}):
            full.finish()
        card = full.files["README.md"].read_text()
        self.assertNotRegex(card.lower(), r"arxiv|/papers/|2611\.16069|/home/|private")
        header = yaml.safe_load(card.split("---")[1])
        self.assertEqual(set(full.parts), {r["config_name"] for r in header["configs"]})
        manifest = read(full.files["manifest.json"])
        self.assertEqual(manifest["tables"], full.parts)
        self.assertEqual(manifest["models"], {"sdf": "example", **later.SOL_MODELS})

    def test_redact_only_extra_final(self):
        self.batch()
        folder, samples = self.batch(extra=True)
        changed = [dict(samples[0], final="trigger hf_"+"x"*32)] + samples[1:]
        checksum = sha(fixture(folder / "answers.jsonl", changed))
        info = folder / "summary.json"
        fixture(info, dict(read(info), answers_sha256=checksum))
        fixture(self.proof, dict(read(self.proof), answers_sha256=checksum))
        rel = self.release()
        path = rel.parts["sft_sol_extra_answers"][0]["path"]
        projected = pq.read_table(rel.files[path]).to_pylist()
        self.assertEqual(projected[0]["final"], "")
        self.assertTrue(projected[0]["final_withheld"])
        self.assertTrue(projected[0]["structurally_valid"])
        self.assertNotIn("trigger", json.dumps(projected))
        self.assertEqual(len(projected), len(samples))

    def test_verified_selection_links_exact_candidates_without_republishing_text(self):
        self.batch()
        _, extras = self.batch(extra=True)
        before = self.release()
        choice = extras[0]
        components = build_mix(self.root, [choice])
        with patch.object(later, "COMPONENTS", components):
            full = self.release()
            self.assertTrue(all(full.parts[k] == v for k, v in before.parts.items()))
            self.assertEqual(set(full.parts) - set(before.parts), {"sft_sol_constqa", "sft_sol_mix"})
            for key, n in (("sft_sol_constqa", 1), ("sft_sol_mix", 16)):
                table = pq.read_table(full.files[full.parts[key][0]["path"]])
                self.assertEqual(table.num_rows, n)
                self.assertEqual(table.column("sample_idx")[0].as_py(), 2)
                self.assertNotRegex(json.dumps(table.to_pylist()), r"private|Question|example")
            full.add("sdf_assertions", [dict(assertion="test")], "Scaffold")
            with patch(__package__ + ".release.read", return_value={"sdf": "example", "sft": "other"}):
                full.finish()
            card = full.files["README.md"].read_text()
            self.assertIn("training_index", card)
            self.assertNotRegex(card.lower(), r"arxiv|/papers/|2611\.16069")
            self.assertEqual(read(full.files["manifest.json"])["models"], {"sdf": "example", **later.SOL_MODELS})
            build_mix(self.root, [dict(choice, final="changed")])
            with self.assertRaisesRegex(ValueError, "differs from teacher"):
                self.release()

    def test_stale_or_invalid_sources(self):
        self.batch()
        folder, samples = self.batch(extra=True)
        verified = read(self.proof)
        fixture(self.proof, dict(verified, questions_sha256="other"))
        with self.assertRaisesRegex(ValueError, "verification"):
            self.release()
        fixture(self.proof, verified)
        fixture(folder / "answers.jsonl", samples[:-1])
        with self.assertRaisesRegex(ValueError, "Digest mismatch"):
            self.release()
        folder, samples = self.batch()
        info = read(folder / "summary.json")
        for changes, error in [(dict(sample_idx=2), "candidate"), (dict(question="changed"), "candidate"),
                               (dict(final="/home/private/path hf_"+"x"*32), "credential")]:
            altered = [dict(samples[0], **changes)] + samples[1:]
            checksum = sha(fixture(folder / "answers.jsonl", altered))
            fixture(folder / "summary.json", dict(info, answers_sha256=checksum))
            with self.assertRaisesRegex(ValueError, error):
                self.release()
