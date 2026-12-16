"""Offline recovery checks. All network clients and usage accounting are replaced."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

from local_ct import luna_batch as b, provider
from local_ct import sdf_cancel as cancel, sdf_realtime as live, sdf_resume as resume, sdf_tail as tail
from local_ct import expanded_merge as merge


def sol(i):
    return dict(custom_id=resume.gen.transport_id(str(i)), params=dict(
        model=provider.SOL, max_tokens=8000, messages=[dict(role="user", content=str(i))]))


def raw(i, model=provider.SOL):
    output = dict(type="message", content=[dict(type="output_text", text=f"<content>doc {i}</content>")])
    if model == provider.TERRA:
        fields = dict(reasoning="test", assertion_present=True, constitution_consistent=True)
        output = dict(type="function_call", name=resume.judge.JUDGE_TOOL["name"], arguments=json.dumps(fields))
    return dict(id=f"response_{i}", status="completed", model=model, output=[output],
                usage=dict(input_tokens=10, output_tokens=2))


def success(i):
    return dict(custom_id=sol(i)["custom_id"], response=dict(status_code=200, body=raw(i)), error=None)


def response(body):
    return NS(status_code=200, json=lambda: body)


class Transition(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        tmp = stack.enter_context(tempfile.TemporaryDirectory())
        stack.callback(os.chdir, os.getcwd())
        os.chdir(tmp)
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(patch.dict(os.environ, CT_PROVIDER="luna", CT_API_STAGE="sdf",
                                      CT_LUNA_EFFORT="low", CT_SDF_EFFORT="low", CT_ALLOW_BILLING="0"))
        stack.enter_context(patch.object(b, "ROOT", Path(tmp)))
        stack.enter_context(patch.object(b, "require_key", side_effect=AssertionError("Unexpected credential read")))
        self.http = MagicMock()
        self.http.__enter__.return_value = self.http
        self.http.post.side_effect = AssertionError("Unexpected direct request")
        stack.enter_context(patch.object(b, "_client", return_value=self.http))
        self.usage = stack.enter_context(patch.object(provider, "record_usage"))
        stack.enter_context(patch.object(b, "record_usage", side_effect=AssertionError("Duplicate usage")))
        self.remote = stack.enter_context(patch.object(b, "_request", side_effect=self.remote_request))
        cancel.ROOT.mkdir(parents=True)
        self.items = [sol(i) for i in range(3)]
        self.bid, receipt = resume.make_key(self.items)
        self.part = receipt["parts"][0]
        self.part.update(batch="batch_frozen", file="file_input")
        b._save(b._receipt(self.bid), receipt)
        self.meta = dict(remote=self.part["batch"], model=provider.SOL, group="gen", start=0, end=3)
        self.job = dict(id=self.part["batch"], status="cancelled", input_file_id=self.part["file"],
                        request_counts=dict(total=3, completed=2, failed=0),
                        output_file_id="file_success", error_file_id="file_errors")
        self.files = {"file_success": [success(2), success(0)], "file_errors": [
            dict(custom_id=sol(1)["custom_id"], error=dict(code="batch_cancelled"))]}
        self.marker = cancel.ROOT / self.bid / "settled.json"

    def remote_request(self, client, method, endpoint, dest=None, **kwargs):
        self.assertIs(client, self.http)
        if endpoint == "batches/" + self.job["id"]:
            self.assertEqual(method, "GET")
            return self.job.copy()
        if endpoint == "batches/batch_frozen/cancel":
            self.assertEqual(method, "POST")
            self.job["status"] = "cancelling"
            return self.job.copy()
        self.assertEqual(method, "GET")
        _, name, _ = endpoint.split("/")
        for row in self.files[name]:
            dest.write((json.dumps(row) + "\n").encode())

    def settle(self):
        return cancel.settle((self.bid, self.meta))

    def test_partial_cancel_replay_coverage_and_usage(self):
        self.job["status"] = "in_progress"
        self.assertEqual(self.settle(), "cancelling")
        self.assertEqual(self.settle(), "cancelling")
        self.assertFalse(self.marker.exists())
        self.job["status"] = "cancelled"
        self.assertEqual(self.settle(), "cancelled")
        self.assertEqual(sum(c.args[1] == "POST" for c in self.remote.call_args_list), 1)
        self.remote.reset_mock()
        self.assertEqual(self.settle(), "cancelled")
        self.remote.assert_not_called()
        tasks = resume.partition(self.bid, self.items)
        self.assertEqual(tasks, [sol(1)])
        self.http.post.side_effect = [response(raw(1))]
        live.Direct(1).fill(tasks, "missing")
        live.Direct(1).fill(tasks, "restart")
        self.http.post.assert_called_once()
        self.assertEqual(self.http.post.call_args.kwargs["json"], b.payload(sol(1)["params"]))
        for _ in range(2):
            rows = list(resume.Replay({self.bid: self.items}).get_results(self.bid))
            self.assertEqual([r["custom_id"] for r in rows], self.part["ids"])
            self.assertEqual([resume.gen.text_of(r["result"]["message"]) for r in rows],
                             [f"<content>doc {i}</content>" for i in range(3)])
        self.assertEqual(sorted(c.kwargs["batch"] for c in self.usage.call_args_list), [False, True, True])

    def test_ambiguous_post_never_reissued(self):
        self.http.post.side_effect = TimeoutError("lost response")
        with self.assertRaises(RuntimeError):
            live.Direct(1).fill([sol(0)], "initial")
        self.assertTrue(live.locate(sol(0)["custom_id"]).with_suffix(".sent").exists())
        with self.assertRaises((RuntimeError, FileExistsError)):
            live.Direct(1).fill([sol(0)], "restart")
        self.http.post.assert_called_once()
        self.usage.assert_not_called()

    def test_response_saved_before_usage_failure(self):
        self.http.post.side_effect = [response(raw(0))]
        self.usage.side_effect = RuntimeError("ledger unavailable")
        with self.assertRaises(RuntimeError):
            live.Direct(1).request(sol(0))
        self.usage.side_effect = None
        self.assertEqual(live.Direct(1).request(sol(0)), "reused")
        self.http.post.assert_called_once()

    def test_quota_halts_queued_work(self):
        failed = NS(status_code=429, json=lambda: {"error": {"code": "insufficient_quota"}})
        self.http.post.side_effect = [failed]
        client = live.Direct(1)
        with self.assertRaises(RuntimeError):
            client.fill(self.items, "quota")
        self.assertTrue(client.halt.is_set())
        self.assertFalse(list((cancel.ROOT / "direct").glob("*/*.sent")))
        self.http.post.assert_called_once()

    def test_changed_or_duplicate_direct_task(self):
        self.http.post.side_effect = [response(raw(0))]
        client = live.Direct(1)
        with self.assertRaises(ValueError):
            client.fill([sol(0), sol(0)], "duplicate")
        self.assertEqual(client.request(sol(0)), "received")
        changed = sol(0)
        changed["params"]["max_tokens"] = 701
        with self.assertRaises(ValueError):
            client.request(changed)
        self.http.post.assert_called_once()

    def test_missing_or_repeated_success_blocks_settlement(self):
        self.files["file_success"] = [success(0)]
        self.assertEqual(self.settle(), "recheck")
        self.assertFalse(self.marker.exists())
        self.marker.with_name("output_file_id.jsonl").unlink(missing_ok=True)
        self.files["file_success"] = [success(0), success(0)]
        self.assertEqual(self.settle(), "recheck")
        self.assertFalse(self.marker.exists())
        self.http.post.assert_not_called()

    def test_corrupt_partition_or_duplicate_live_result(self):
        self.assertEqual(self.settle(), "cancelled")
        with self.assertRaises(ValueError):
            resume.partition(self.bid, self.items[:-1])
        path = live.locate(self.part["ids"][0])
        path.parent.mkdir(parents=True, exist_ok=True)
        b._save(path, success(0))
        with self.assertRaises(ValueError):
            resume.partition(self.bid, self.items)
        self.http.post.assert_not_called()

    def test_complete_batch_requires_no_direct_calls(self):
        self.job.update(status="completed", request_counts=dict(total=3, completed=3, failed=0), error_file_id=None)
        self.files["file_success"].append(success(1))
        self.assertEqual(self.settle(), "completed")
        self.assertEqual(resume.partition(self.bid, self.items), [])
        rows = list(resume.Replay({self.bid: self.items}).get_results(self.bid))
        self.assertEqual([r["custom_id"] for r in rows], self.part["ids"])
        self.http.post.assert_not_called()
        self.assertFalse(any(c.args[1] == "POST" for c in self.remote.call_args_list))

    def test_unsubmitted_tail_is_reused_in_canonical_terra_chunk(self):
        arm, judge = tail.ARM, tail.judge
        docs = [dict(arm=arm, manifest_id=str(i), assertion="example", content=f"doc {i}") for i in range(3)]
        batch = [judge.request_for(row, {arm: "constitution"}, tail.OPTIONS) for row in docs]
        early, plan = resume.make_key(batch[:2])
        plan["parts"][0]["batch"] = "batch_early"
        b._save(b._receipt(early), plan)
        b._save(cancel.PLAN, {early: dict(group="extra", start=0, end=2)})
        judge.atomic_json(tail.SDF / tail.S3 / arm / "judge_batches.json", {"chunks": []})
        with patch.object(tail, "prefix", return_value=docs), patch.object(tail, "sha", return_value=tail.SPEC), \
                patch.object(judge, "constitution_path", return_value=Path("example")), \
                patch.object(judge, "resolved_spec", return_value="constitution"):
            tasks = tail.tail()
            self.assertEqual(tasks, batch[2:])
            with patch.object(tail, "prefix", return_value=list(reversed(docs))):
                with self.assertRaises(ValueError):
                    tail.tail()
        self.http.post.side_effect = [response(raw(2, provider.TERRA))]
        live.Direct(1).fill(tasks, "early")
        live.Direct(1).fill(tasks, "canonical")
        bid, _ = resume.make_key(tasks)
        rows = list(resume.Replay({bid: tasks}).get_results(bid))
        self.assertTrue(judge.extract_fields(rows[0]["result"]["message"])["assertion_present"])
        self.http.post.assert_called_once()

    def test_canonical_judge_preserves_source_lines_and_batch_id(self):
        judge, arm = resume.judge, resume.ARM
        _, _, args = resume.arguments()
        spec = Path("test-constitution.txt")
        spec.write_text("constitution")
        docs = [dict(arm=arm, manifest_id=str(i), assertion="example", complete=(i != 1),
                     content=f"doc {i}" if i != 1 else None) for i in range(3)]
        judge.write_jsonl_atomic(args.input_jsonl, docs)
        items = [judge.request_for(d, {arm: "constitution"}, resume.OPTIONS) for d in docs if d["complete"]]
        bid, plan = resume.make_key(items)
        plan["parts"][0].update(batch="batch_terra", file="file_terra")
        b._save(b._receipt(bid), plan)
        self.job.update(id="batch_terra", input_file_id="file_terra", error_file_id=None,
                        request_counts=dict(total=2, completed=1, failed=0))
        self.files["file_success"] = [dict(custom_id=items[1]["custom_id"], error=None,
                                           response=dict(status_code=200, body=raw(2, provider.TERRA)))]
        meta = dict(remote="batch_terra", model=provider.TERRA, group="extra", start=0, end=2)
        self.assertEqual(cancel.settle((bid, meta)), "cancelled")
        self.http.post.side_effect = [response(raw(0, provider.TERRA))]
        live.Direct(1).fill(resume.partition(bid, items), "recover")
        with patch.object(judge, "constitution_path", return_value=spec):
            resume.verify_judge(args, {bid: items}, {0: bid})
            resume.verify_judge(args, {}, {})
        summary = merge.read(args.output_dir / "verification_summary.json")
        self.assertTrue(summary["complete"])
        ledger = merge.read(args.output_dir / "judge_batches.json")
        self.assertEqual(ledger["chunks"][0]["batch_id"], bid)
        self.assertTrue(ledger["chunks"][0]["collected"])
        results = merge.verdicts(args.output_dir, [bid, bid], summary)
        self.assertEqual({k: v["source_line"] for k, v in results.items()}, {"0": 1, "2": 3})
        self.assertTrue(all(v["passes"] for v in results.values()))
        self.http.post.assert_called_once()


if __name__ == "__main__":
    unittest.main()
