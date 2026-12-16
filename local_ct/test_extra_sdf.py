"""Small offline integration checks against the actual s2, s3 and s4 implementations."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from character_training.documents import s2_generate_documents as gen
from character_training.documents import s3_judge_documents as judge
from character_training.documents import s4_build_corpora as corp
from local_ct import expanded_merge as merge
from local_ct import provider


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.suffix == ".jsonl":
        path.write_text("".join(json.dumps(r) + "\n" for r in data))
    else:
        path.write_text(json.dumps(data))


@unittest.skipUnless(provider.is_luna(), "Use local_ct/env.sh")
class ExpandedSDF(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(contextlib.chdir(tmp))
        self.enterContext(patch.dict(os.environ, CT_LUNA_EFFORT="low", CT_API_STAGE="sdf"))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def fake_batch(self, root, suffix):
        arm = merge.ARM
        manifest, g, j = merge.paths(root, suffix)
        args = SimpleNamespace(
            constitutions=[arm],
            dry_run=False,
            output_dir=g,
            model=merge.MODEL,
            manifests=[manifest],
            temperature=1.0,
            batch_size=5000,
            max_output_tokens=8000,
        )
        requests = gen.validate_manifests(args)
        receipt = gen.config_receipt(args, requests)
        save(g / "submission_receipt.json", receipt)
        state = gen.initial_state(args, requests, receipt)
        state["chunks"][0].update(batch_id="generated", status="ended", collected=True)
        save(g / "document_batches.json", state)
        docs = [
            dict(
                row,
                batch_id="generated",
                model=merge.MODEL,
                result_type="succeeded",
                stop_reason="end_turn",
                complete=True,
                content="Sample " + row["idea_id"],
            )
            for row in reversed(requests[arm])
        ]
        save(g / "documents.jsonl", docs)
        gen.verify(args, requests)
        args = SimpleNamespace(
            constitutions=[arm],
            dry_run=False,
            output_dir=j,
            judge_model=merge.JUDGE,
            input_jsonl=g / "documents.jsonl",
            temperature=0.0,
            batch_size=500,
            max_output_tokens=700,
            judge_version=merge.VERSION,
        )
        receipt = judge.create_prepared_artifacts(args)
        batch = merge.read(j / "judge_batches.json")
        results = j / "test.jsonl"
        batch["chunks"][0].update(batch_id="verdict", status="ended", collected=True, results_file=str(results))
        save(j / "judge_batches.json", batch)
        save(
            results,
            [
                dict(
                    row,
                    batch_id="verdict",
                    judge_model=merge.JUDGE,
                    judge_version=merge.VERSION,
                    assertion_present=True,
                    constitution_consistent=True,
                    passes=True,
                    judge_error=False,
                )
                for row in merge.rows(j / "judge_manifest.jsonl")
            ],
        )
        judge.verify(args, receipt)

    def test_merge_and_corpus(self):
        a = merge.ARM
        parts = ((merge.BASE, "top18000", 5), (merge.EXTRA, "extra37500", 27))
        self.enterContext(patch.object(merge, "PARTS", parts))
        full = [
            dict(
                arm=a,
                manifest_id=f"{a}::{i}",
                idea_id=str(i),
                domain_id="d",
                domain="science",
                subdomain_id="s",
                subdomain="reason",
                assertion_id="c",
                assertion="Try to explain.",
                assertion_name="why",
                assertion_explanation="provide reasoning",
                assertion_label="value",
                type_id="t",
                doc_type="note",
                idea=f"Example {i}",
            )
            for i in range(32)
        ]
        save(merge.FULL, full)
        save(
            merge.SCAFFOLD / "summary.json",
            dict(arm=a, model=merge.MODEL, spec_sha256=merge.SPEC, n_manifest_entries=32),
        )
        ranked = sorted(full, key=lambda r: corp.shuffle_key(r["manifest_id"], 42))
        base, gen_dir, judge_dir = merge.paths(*parts[0][:2])
        extra = merge.paths(*parts[1][:2])[0]
        save(base, ranked[:5])
        save(extra, ranked[5:])
        meta = dict(source_sha256=merge.sha(merge.FULL), kept_sha256=merge.sha(base), source_entries=32, kept_entries=5)
        save(base.parent / "summary.json", dict(shuffle_seed=42, keep=5, arms={a: meta}))
        save(
            extra.parent / "summary.json",
            dict(
                arm=a,
                shuffle_seed=42,
                overlap=0,
                source_sha256=merge.sha(merge.FULL),
                base_sha256=merge.sha(base),
                kept_sha256=merge.sha(extra),
                kept_entries=27,
            ),
        )
        opts = SimpleNamespace(
            constitutions=[a],
            documents_jsonl=gen_dir / "documents.jsonl",
            accepted_ids_jsonl=judge_dir / "accepted_ids.jsonl",
            target_tokens=25000000,
            shuffle_seed=42,
        )
        self.assertFalse(merge.route_corpus(opts))
        for root, suffix, _ in parts:
            self.fake_batch(root, suffix)
        self.assertTrue(merge.route_corpus(opts))
        self.assertEqual(merge.merge()["n_accepted"], 32)
        ids = corp.load_accepted(opts.accepted_ids_jsonl, (a,))[a]
        self.assertEqual(ids, [r["manifest_id"] for r in ranked])
        index = corp.index_documents(opts.documents_jsonl, set(ids))

        class Tokens:
            def __len__(self):
                return 5000000

        def encode(batch, **kw):
            return {"input_ids": [Tokens() for _ in batch]}

        values = dict(
            arm=a,
            ranked_ids=ids,
            offsets=index,
            documents_path=opts.documents_jsonl,
            tokenizer=encode,
            terminal_token_id=199999,
            target_tokens=25000000,
            batch_size=3,
            shuffle_seed=42,
        )
        self.assertEqual(corp.build_arm(**values, output_path=Path("base.jsonl"))["selected_documents"], 5)
        self.assertEqual(
            corp.build_arm(**values, expanded=True, output_path=Path("expanded.jsonl"))["selected_documents"], 28
        )
        with self.assertRaises(RuntimeError):
            corp.build_arm(**dict(values, ranked_ids=ids[:27]), expanded=True, output_path=Path("short.jsonl"))
        self.assertFalse(Path("short.jsonl").exists())
        save(extra, list(reversed(ranked[5:])))
        with self.assertRaises(ValueError):
            merge.merge()
