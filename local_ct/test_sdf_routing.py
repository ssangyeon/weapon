"""Offline regression tests for the SDF generator / attribution boundary."""

import json
import os
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from character_training.documents import s1_scaffold as scaffold
from character_training.documents import s2_generate_documents as generate
from character_training.documents import s3_judge_documents as judge
from local_ct import luna_batch, provider
from src.costs import usd_per_mtok


@unittest.skipUnless(provider.is_luna(), "Requires the OpenAI configuration in local_ct/env.sh")
class SDFRoutingTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(luna_batch, "ROOT", self.root))
        self.enterContext(patch.dict(os.environ, CT_API_STAGE="sdf", CT_SDF_EFFORT="low", CT_LUNA_EFFORT="low"))
        self.arm = "local_value_grounded"
        self.specs = {self.arm: "Test constitution"}
        self.doc = dict(
            arm=self.arm,
            manifest_id="item_1",
            domain="values",
            subdomain="clarity",
            assertion="Be clear.",
            assertion_name="clarity",
            assertion_explanation="Reduce ambiguity.",
            assertion_label="value",
            doc_type="memo",
            idea="Clear replies",
            content="Provide a clear answer.",
            complete=True,
        )

    def args(self, requested):
        path = self.root / "documents.jsonl"
        path.write_text(json.dumps(self.doc) + "\n")
        cli = [
            "judge",
            "--mode",
            "prepare",
            "--input-jsonl",
            str(path),
            "--constitutions",
            self.arm,
            "--judge-model",
            requested,
            "--judge-version",
            "constitution_attribution_v2",
            "--temperature",
            "0",
            "--max-output-tokens",
            "700",
            "--batch-size",
            "500",
            "--poll-seconds",
            "60",
            "--once",
            "false",
            "--dry-run",
            "false",
            "--dry-run-sample-count",
            "2",
        ]
        with patch.object(sys, "argv", cli):
            args = judge.parse_args()
        args.output_dir = self.root / "judge"
        return args

    def wire(self, item):
        with ExitStack() as stack:
            _, plan, handles = luna_batch._files([item], stack)
            handles[0].seek(0)
            row = json.loads(handles[0].readline())
        self.assertEqual(row["body"]["model"], plan["model"])
        return row["body"]

    def test_live_and_new_launchers_have_identical_terra_receipts(self):
        for requested in ("gpt-6.2-sol", "gpt-6.1-terra", "claude-opus-4-6"):
            args = self.args(requested)
            receipt = judge.create_prepared_artifacts(args)
            body = self.wire(judge.request_for(self.doc, self.specs, args))
            self.assertEqual(body["model"], "gpt-6.1-terra")
            self.assertEqual(receipt["judge_model"], body["model"])
            self.assertEqual(receipt["cost_estimate"]["input_usd_per_mtok"], 0.5)
            self.assertEqual(receipt["cost_estimate"]["output_usd_per_mtok"], 2.5)
            self.assertEqual(body["reasoning"], {"effort": "low"})
            self.assertEqual(body["max_output_tokens"], 700)
            self.assertEqual(body["tool_choice"]["name"], "record_attribution")
            self.assertTrue(body["tools"][0]["strict"])

    def test_generators_and_later_stages(self):
        self.assertEqual(scaffold.FROZEN_MODEL, "gpt-6.2-sol")
        args = SimpleNamespace(model=generate.FROZEN_MODEL, max_output_tokens=8000, temperature=1.0)
        group = {"arm": self.arm, "start": 0, "end": 1}
        item = generate.build_requests(args, group, {self.arm: [self.doc]}, self.specs)[0]
        body = self.wire(item)
        self.assertEqual(body["model"], "gpt-6.2-sol")
        self.assertEqual(body["max_output_tokens"], 8000)
        self.assertEqual(provider.rates(body["model"], batch=True), (1.0, 5.0))
        for teacher in ["claude-opus-4-8", "claude-sonnet-4-6"]:
            self.assertEqual(provider.model_id(teacher), "gpt-6-luna")

    def test_dated_terra_batch_ledger(self):
        self.assertEqual(usd_per_mtok("gpt-6.1-terra"), {"in": 1.0, "out": 5.0})
        raw = dict(
            id="fixture",
            model="gpt-6.1-terra-2026-12-01",
            usage=dict(input_tokens=6000, output_tokens=200, input_tokens_details=dict(cached_tokens=1000)),
        )
        provider.record_usage(raw, batch=True, root=self.root)
        line = json.loads((self.root / "logs/luna-usage.jsonl").read_text())
        self.assertEqual(line["model"], "gpt-6.1-terra")
        self.assertAlmostEqual(line["estimated_usd"], (5000 * 0.5 + 1000 * 0.025 + 200 * 2.5) / 1e6)
