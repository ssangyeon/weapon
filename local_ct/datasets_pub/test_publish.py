"""Offline regression tests for the dataset projections. No Hub calls."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow.parquet as pq

from . import ARM, digest, ids, scan, sha
from .documents import documents, training_rows
from .later import public_code
from .release import Release


def fixture(path, records):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.suffix == ".jsonl":
        path.write_text("".join(json.dumps(row) + "\n" for row in records))
    else:
        path.write_text(json.dumps(records))
    return path


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.release = Release(self.base / "release")

    def test_synthetic_traceback_is_preserved_but_other_paths_are_checked(self):
        example = 'File "/home/user/project/check_config.py", line 12'
        self.release.add("sdf_extra_documents", [{"text": example}], "Traceback")
        file = self.release.files["data/sdf/sdf_extra_documents/train.parquet"]
        self.assertEqual(pq.read_table(file).column("text")[0].as_py(), example)
        for other in (example + " /home/private/notes", example + " hf_"+"q"*32,
                      example.replace("user/", "someone/")):
            with self.assertRaises(ValueError):
                self.release.add("sdf_training", [{"text": other}], "Blocked")
        with self.assertRaises(ValueError):
            self.release.add("sdf_assertions", [{"text": example}], "Blocked")

    def test_no_hub_paper_link(self):
        self.release.add("sdf_assertions", [{"assertion": "sample"}], "Sample")
        with patch(__package__ + ".release.read", return_value={"sdf": "example"}):
            self.release.finish()
            card = self.release.files["README.md"].read_text().lower()
            self.assertNotRegex(card, r"arxiv|/papers/|2611\.16069")
            self.release.notes["sdf_assertions"] = "arxiv:0000.00000"
            with self.assertRaises(ValueError):
                self.release.finish()

    def test_hyphenated_idea_names_and_api_keys(self):
        scan("risk-" + "communication-with-vulnerable-audiences")
        scan("task-" + "planning-and-verification-checklist")
        for prefix in ("sk-", "example=sk-", "sk-proj-", "prefixsk-proj-", "prefixsk-svcacct-"):
            with self.assertRaises(ValueError):
                scan(prefix + "Z" * 36)

    def test_public_code_hides_home_prefix_only(self):
        original = "print('/home/" + "example/output.txt')"
        self.assertEqual(public_code(original), "print('~/output.txt')")
        with self.assertRaises(ValueError):
            scan(original)
        with self.assertRaises(ValueError):
            scan(public_code(original + " hf_" + "q" * 32))

    def test_reject_secrets_and_bad_ids(self):
        for s in ("hf_" + "x" * 36, "sk-" + "y" * 35, "-----BEGIN " + "OPENSSH PRIVATE " + "KEY-----"):
            with self.assertRaises(ValueError):
                scan(s)
        with self.assertRaises(ValueError):
            ids([dict(id="duplicate")] * 2, "id")
        with self.assertRaises(ValueError):
            self.release.add("../unexpected", [dict(id="id")], "Invalid")

    def test_documents_and_verdicts(self):
        gen = self.base / "s2_generate_documents" / ARM
        judge = self.base / "s3_judge_documents" / ARM
        raw = fixture(
            gen / "documents.jsonl",
            [
                dict(arm=ARM, manifest_id=k, idea_id=k, content=k, complete=k != "unfinished", raw_response="private")
                for k in ("a", "b", "unfinished")
            ],
        )
        selected = {"a", "b", "unfinished"}
        summary = dict(complete=False, arms={ARM: dict(complete_documents=2, collected_rows=3)})
        fixture(gen / "verification_summary.json", summary)
        with patch(__package__ + ".documents.SDF", self.base):
            documents(self.release, selected)
            self.assertFalse(self.release.files)
            fixture(gen / "verification_summary.json", dict(summary, complete=True))
            fixture(
                judge / "verification_summary.json",
                dict(
                    complete=True,
                    judge_model="gpt-6.1-terra",
                    input_sha256=sha(raw),
                    n_judgments=2,
                    by_arm={ARM: dict(n_accepted=1)},
                ),
            )
            fixture(judge / "accepted_ids.jsonl", [dict(manifest_id="a")])
            fixture(
                judge / "judgments.jsonl",
                [
                    dict(
                        manifest_id=k,
                        content_sha256=digest(k),
                        passes=k == "a",
                        assertion_present=k == "a",
                        constitution_consistent=True,
                        judge_error=False,
                        judge_reasoning="private",
                    )
                    for k in ("a", "b")
                ],
            )
            documents(self.release, selected)

            def load(key):
                part = self.release.parts[key][0]
                return pq.read_table(self.release.files[part["path"]]).to_pylist()

            self.assertIsNone(load("sdf_documents")[-1]["text"])
            self.assertEqual([r["text"] for r in load("sdf_accepted")], ["a"])
            for key in self.release.parts:
                self.assertNotIn("private", json.dumps(load(key)))
            fixture(judge / "accepted_ids.jsonl", [dict(manifest_id="b")])
            with self.assertRaisesRegex(ValueError, "decision mismatch"):
                documents(Release(self.base / "invalid"), selected)

    def test_plan_and_token_budget(self):
        docs = [dict(manifest_id="a", text="one")]
        data = [dict(id="a", input_tokens=[22], target_tokens=[199999], weights=[1.0])]
        plan = dict(
            sequence=[dict(row_id="a", source_index=0, input_tokens=1, trained_tokens=1)],
            summary=dict(rows=1, trained_tokens=1),
        )
        it = training_rows(docs, plan, data)
        self.assertEqual(next(it)["manifest_id"], "a")
        with self.assertRaisesRegex(ValueError, "Training totals"):
            next(it)
        data[0]["id"] = "other"
        with self.assertRaisesRegex(ValueError, "ID mismatch"):
            list(training_rows(docs, plan, data))


if __name__ == "__main__":
    unittest.main()
