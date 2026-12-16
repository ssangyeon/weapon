"""Offline tests for early scoring. Never use a live API client."""
import contextlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from local_ct import early_terra as prime, terra_ranges as bounds, terra_watch as watch
from local_ct import luna_batch, provider

ARM = bounds.ARM
judge = prime.judge


def sample(i):
    return dict(arm=ARM, manifest_id=str(i), assertion="test assertion",
                content=f"example {i}", complete=True, batch_id="sol", result_type="succeeded")


@unittest.skipUnless(provider.is_luna(), "Use local_ct/env.sh")
class EarlyTerra(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(contextlib.chdir(tmp))
        self.enterContext(patch.object(luna_batch, "ROOT", Path(tmp)))
        self.enterContext(patch.dict(os.environ, CT_SDF_EFFORT="low", CT_API_STAGE="sdf"))
        self.enterContext(patch.object(luna_batch, "_client", side_effect=AssertionError("Unexpected HTTP")))

    def test_boundaries(self):
        judge.atomic_json(bounds.CUT, dict(arm=ARM, model=provider.TERRA, complete_prefix=12995))
        base = list(bounds.ranges(bounds.BASE.resolve(), 17994))
        self.assertEqual(base[25:27], [(12500,12995), (12995,13495)])
        self.assertEqual(base[-1], (17495,17994))
        self.assertEqual(list(bounds.ranges(bounds.EXTRA, 17994))[25], (12500,13000))
        self.assertEqual(list(bounds.ranges(bounds.CUT.parent, 5300, 5000)), [(0,5000), (5000,5300)])
        with self.assertRaises(ValueError):
            list(bounds.ranges(bounds.BASE, 12994))

    def test_only_committed_complete(self):
        folder = bounds.CUT.parent
        config = {"model": provider.SOL, ARM+"_spec_sha256": prime.SPEC}
        chunks = [dict(batch_id="sol", request_count=2, collected=True)]
        judge.atomic_json(folder/"document_batches.json", dict(config=config, chunks=chunks))
        docs = [sample(1), dict(sample(2), complete=False), dict(sample(3), batch_id="pending")]
        (folder/"documents.jsonl").write_text("".join(json.dumps(r)+"\n" for r in docs) + '{"partial"')
        self.assertEqual(prime.prefix(prime.SDF), [sample(1)])

    def test_reuse_and_drift(self):
        specs = {ARM: "constitution"}
        data = [sample(1), sample(2)]
        folder = prime.ROOT/"base"
        def mock_submit(requests):
            with contextlib.ExitStack() as stack:
                key, plan, _ = luna_batch._files(requests, stack)
            plan["parts"][0]["batch"] = "remote"
            judge.atomic_json(luna_batch._receipt(key), plan)
            return key
        with patch.object(judge.BatchClient, "submit", side_effect=mock_submit) as submit:
            saved = prime.request_batch(folder, 0, data, specs, True)
            self.assertEqual(prime.request_batch(folder, 0, data, specs, True), saved)
            submit.assert_called_once()
        args = NS(output_dir=bounds.BASE.resolve(), batch_size=500)
        requests = [judge.request_for(r, specs, prime.OPTIONS) for r in data]
        chunk = dict(start=0, end=2, request_count=2, chunk_id="example")
        client = Mock()
        judge.submit_one(client, args, Path("state.json"), {"chunks":[chunk]}, chunk, requests)
        self.assertEqual(chunk["batch_id"], saved["batch_id"])
        client.submit.assert_not_called()
        with self.assertRaises(ValueError):
            bounds.reuse(args, chunk, list(reversed(requests)))
        with self.assertRaises(ValueError):
            bounds.reuse(args, dict(chunk, end=3), requests)

    def test_early_decisions(self):
        fields = dict(assertion_present=True, constitution_consistent=True, reasoning="test")
        msg = NS(stop_reason="tool_use", content=[NS(type="tool_use", name=judge.JUDGE_TOOL["name"], input=fields)])
        result = dict(message=msg, type="succeeded")
        self.assertEqual(watch.decision(result), "passed")
        fields["assertion_present"] = False
        self.assertEqual(watch.decision(result), "rejected")
        msg.stop_reason = "max_tokens"
        self.assertEqual(watch.decision(result), "invalid")
        self.assertEqual(watch.decision({"type":"errored"}), "invalid")


if __name__ == "__main__":
    unittest.main()
