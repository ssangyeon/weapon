"""Offline tests for expanded SDF releases using a small two-part manifest."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import ARM, digest, scan, sha
from . import documents as doc


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in data) if isinstance(data, list) else json.dumps(data))
    return sha(path)


class Tables(dict):
    def add(self, name, data, title, **kwargs):
        if name in self:
            raise AssertionError("Table collision")
        self[name] = list(data)
        scan(json.dumps(self[name]))


class ExpandedTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.base = root / "scripts"
        self.extra = root / "extra37500/scripts"
        self.combined = root / "combined55500"
        self.s4 = self.base / "s4_build_corpora" / ARM
        patched = patch.multiple(doc, SDF=self.base, BASE_COUNT=2, EXTRA_COUNT=3)
        patched.start()
        self.addCleanup(patched.stop)
        self.manifest = [dict(manifest_id=k, idea_id="idea-" + k, arm=ARM) for k in "abcde"]
        write(self.base / "s1_scaffold" / ARM / "future_documents_manifest.jsonl", self.manifest)
        self.subset = self.extra / "s2a_subsample_manifests" / ARM / f"{ARM}_manifest_extra37500.jsonl"
        write(self.subset, self.manifest[2:])
        self.sources = {}
        self.full = {"documents": [], "judgments": [], "accepted_ids": []}

    def release(self):
        out = Tables()
        doc.documents(out, {"a", "b"})
        self.assertNotIn("private", json.dumps(out))
        return out

    def batch(self, root, entries, judge=True):
        gen = root / "s2_generate_documents" / ARM
        attr = root / "s3_judge_documents" / ARM
        docs, judgments, accepted = [], [], []
        for row in entries:
            k = row["manifest_id"]
            docs.append(dict(row, content=k if k != "e" else None, complete=k != "e", raw_response="private"))
            if k == "e":
                continue
            judgments.append(dict(
                manifest_id=k, arm=ARM, content_sha256=digest(k), assertion_present=k != "b",
                constitution_consistent=True, passes=k != "b", judge_error=False, judge_reasoning="private",
            ))
            if k != "b":
                accepted.append(dict(manifest_id=k, arm=ARM))
        for path, data in [(gen / "documents.jsonl", docs), (attr / "judgments.jsonl", judgments),
                           (attr / "accepted_ids.jsonl", accepted)]:
            self.sources[str(path)] = write(path, data)
            self.full[path.stem].extend(data)
        write(gen / "verification_summary.json", dict(
            complete=True, arms={ARM: dict(complete_documents=len(judgments), collected_rows=len(docs))},
        ))
        write(attr / "verification_summary.json", dict(
            complete=judge, judge_model=doc.JUDGE, input_sha256=self.sources[str(gen / "documents.jsonl")],
            n_judgments=len(judgments), by_arm={ARM: dict(n_accepted=len(accepted))},
        ))

    def merge(self):
        info = dict(
            complete=True, arm=ARM, model="gpt-6.2-sol", judge_model=doc.JUDGE, judge_version="constitution_attribution_v2",
            n_documents=5, n_complete=4, n_judgments=4, n_accepted=3, n_judge_errors=0, sources=self.sources,
        )
        for name, records in self.full.items():
            info[name + "_sha256"] = write(self.combined / (name + ".jsonl"), records)
        write(self.combined / "summary.json", info)
        return info

    def corpus(self, info, target=25100000, keys="ac"):
        data = [
            dict(manifest_id=k, idea_id="idea-" + k, assertion_id="assertion", text=k, content_sha256=digest(k),
                 shuffle_rank=i, content_tokens=target // len(keys) - 1, training_tokens_with_terminal=target // len(keys))
            for i, k in enumerate(keys)
        ]
        part = dict(
            output_sha256=write(self.s4 / f"{ARM}_{target}.jsonl", data), selected_documents=len(keys),
            actual_training_tokens=target, target_training_tokens=target,
        )
        write(self.s4 / "summary.json", dict(
            arms={ARM: part}, documents_sha256=info["documents_sha256"], accepted_ids_sha256=info["accepted_ids_sha256"],
            target_training_tokens_per_arm=target,
        ))

    def test_independent_progress(self):
        self.assertEqual(list(self.release()), ["sdf_extra_selected"])
        self.batch(self.extra, self.manifest[2:])
        extra = self.release()
        self.assertEqual(len(extra["sdf_extra_judgments"]), 2)
        self.assertEqual(len(extra["sdf_extra_accepted"]), 2)
        self.assertIsNone(extra["sdf_extra_documents"][-1]["text"])
        self.batch(self.base, self.manifest[:2], judge=False)
        partial = self.release()
        self.assertEqual(partial["sdf_extra_documents"], extra["sdf_extra_documents"])
        self.assertNotIn("sdf_accepted", partial)
        self.assertEqual(len(partial["sdf_documents"]), 2)

    def test_base_unchanged(self):
        self.batch(self.base, self.manifest[:2])
        self.corpus(dict(
            documents_sha256=self.sources[str(self.base / "s2_generate_documents" / ARM / "documents.jsonl")],
            accepted_ids_sha256=self.sources[str(self.base / "s3_judge_documents" / ARM / "accepted_ids.jsonl")],
        ), target=25000000, keys="a")
        expected = self.release()
        self.batch(self.extra, self.manifest[2:], judge=False)
        out = self.release()
        self.assertTrue(all(out[k] == v for k, v in expected.items()))
        self.assertNotIn("sdf_extra_accepted", out)

    def test_partition_and_privacy(self):
        write(self.subset, self.manifest[1:4])
        with self.assertRaisesRegex(ValueError, "complement"):
            self.release()
        write(self.subset, self.manifest[2:])
        self.batch(self.extra, self.manifest[2:])
        data = self.full["documents"]
        data[0]["content"] = "hf_" + "x" * 36
        write(self.extra / "s2_generate_documents" / ARM / "documents.jsonl", data)
        with self.assertRaisesRegex(ValueError, "credential"):
            self.release()

    def test_combined_provenance(self):
        self.batch(self.base, self.manifest[:2])
        self.batch(self.extra, self.manifest[2:])
        info = self.merge()
        self.corpus(info)
        self.assertEqual([r["text"] for r in self.release()["sdf_corpus"]], ["a", "c"])
        self.corpus(info, target=25000000)
        self.assertEqual(len(self.release()["sdf_corpus"]), 2)
        self.corpus(info, target=25200000)
        with self.assertRaisesRegex(ValueError, "Unexpected corpus target"):
            self.release()
        self.corpus(info, keys="ab")
        with self.assertRaisesRegex(ValueError, "Unaccepted"):
            self.release()
        self.full["documents"][2]["content"] = "rewritten"
        self.corpus(self.merge())
        with self.assertRaisesRegex(ValueError, "Combined document mismatch"):
            self.release()


if __name__ == "__main__":
    unittest.main()
