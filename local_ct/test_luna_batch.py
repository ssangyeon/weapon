"""Offline OpenAI Batch lifecycle. All HTTP operations are mocked."""
import json
import tempfile
import sys
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

if __package__:
    from . import luna_batch as b
else:
    import luna_batch as b


def requests(n=3, model="gpt-6.2-sol"):
    return [dict(custom_id=f"c{i}", params=dict(model=model, max_tokens=512,
            messages=[dict(role="user", content="private prompt")])) for i in range(n)]


class BatchTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(b, "ROOT", self.root))
        self.usage = self.enterContext(patch.object(b, "record_usage"))
        self.enterContext(patch.object(b, "require_key", return_value="unused"))
        self.enterContext(patch.object(b, "ROWS", 2))
        self.enterContext(patch.object(b.time, "sleep"))
        transport = httpx.MockTransport(self.handle)
        real = httpx.Client
        self.enterContext(patch.object(b.httpx, "Client", side_effect=lambda **kw: real(transport=transport, **kw)))
        self.files, self.jobs = {}, {}
        self.created, self.downloads = 0, 0
        self.fail = self.lost = self.corrupt = self.transient = False
        self.status = "completed"
        self.client = b.LunaBatches()

    def handle(self, r):
        self.assertEqual(r.url.host, "api.openai.com")
        path = r.url.path
        if path == "/v1/files":
            data = r.read()
            self.assertIn(b'requests.jsonl', data)
            self.assertIn(b'\r\n\r\nbatch\r\n', data)
            lines = [json.loads(v) for v in data.splitlines() if v.startswith(b"{")]
            self.assertTrue(lines)
            for row in lines:
                self.assertEqual(row["url"], "/v1/responses")
                self.assertEqual(row["method"], "POST")
                self.assertIn(row["body"]["model"], ("gpt-6.2-sol", "gpt-6-luna"))
            key = f"file-{len(self.files)}"
            self.files[key] = lines
            return httpx.Response(200, json=dict(id=key))
        if path == "/v1/batches":
            if r.method == "GET":
                return httpx.Response(200, json=dict(data=list(self.jobs.values()), has_more=False))
            data = json.loads(r.read())
            self.assertEqual(data["completion_window"], "24h")
            self.assertEqual(data["endpoint"], "/v1/responses")
            self.created += 1
            if self.fail and self.created == 2:
                return httpx.Response(429, json={"error": "must not appear in exceptions"})
            key = f"batch_{len(self.jobs)}"
            count = len(self.files[data["input_file_id"]])
            self.jobs[key] = dict(**data, id=key, status=self.status, created_at=7,
                                  request_counts=dict(total=count, completed=count if self.status == "completed" else 0,
                                                      failed=0), output_file_id="out-" + data["input_file_id"])
            if self.lost:
                self.lost = False
                raise httpx.ReadTimeout("ambiguous result")
            return httpx.Response(200, json=self.jobs[key])
        if path.startswith("/v1/batches/"):
            job = self.jobs[path.split("/")[3]]
            if path.endswith("/cancel"):
                self.assertEqual(r.method, "POST")
                job.update(status="cancelled", output_file_id=None)
            return httpx.Response(200, json=job)
        if path.endswith("/content"):
            self.downloads += 1
            if self.transient:
                self.transient = False
                return httpx.Response(503, json={})
            key = path.split("/")[3]
            if key == "errors":
                return httpx.Response(200, json=dict(custom_id="c0", error=dict(code="failed")))
            records = []
            for row in reversed(self.files[key[4:]]):
                cid = row["custom_id"]
                raw = dict(id="resp_" + cid, model=row["body"]["model"], status="completed",
                           output=[dict(type="message", content=[dict(type="output_text", text="accepted")])],
                           usage=dict(input_tokens=10, output_tokens=3))
                records.append(dict(custom_id=cid, response=dict(status_code=200, body=raw)))
            if self.corrupt == "duplicate":
                records *= 2
            elif self.corrupt == "other":
                records[0]["custom_id"] = "unknown"
            elif self.corrupt == "model":
                records[0]["response"]["body"]["model"] = "other"
            elif self.corrupt == "missing":
                records.pop()
            return httpx.Response(200, text="\n".join(map(json.dumps, records)) + "\n")
        raise AssertionError(path)

    def test_multifile_receipts_results_and_usage(self):
        data = requests()
        bid = self.client.create(requests=data).id
        self.assertEqual(b.LunaBatches().create(requests=data).id, bid)
        self.assertEqual(len(self.files), 2)
        self.assertEqual(self.created, 2)
        path = b._receipt(bid)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertNotIn("private prompt", path.read_text())
        self.assertNotIn("unused", path.read_text())
        status = self.client.retrieve(bid)
        self.assertEqual(status.processing_status, "ended")
        self.assertEqual(status.request_counts.succeeded, 3)
        self.transient = True
        out = list(self.client.results(bid))
        self.assertEqual(self.downloads, 3)
        self.assertEqual([r.custom_id for r in out], ["c1", "c0", "c2"])
        for row in out:
            self.assertEqual(row.result.type, "succeeded")
            self.assertEqual(row.result.message.content[0].text, "accepted")
            self.assertEqual(row.result.message.usage.input_tokens, 10)
        list(self.client.results(bid))
        self.assertEqual(self.usage.call_count, 3)
        self.assertTrue(all(c.kwargs == dict(batch=True) for c in self.usage.call_args_list))

    def test_upload_size_split_and_single_item_rejection(self):
        with patch.object(b, "LIMIT", 300):
            self.client.create(requests=requests(3, "gpt-6-luna"))
            self.assertEqual(len(self.files), 3)
        with patch.object(b, "LIMIT", 10), self.assertRaises(ValueError):
            self.client.create(requests=requests())
        self.assertEqual(len(self.files), 3)

    def test_ambiguous_outcome_reconciled(self):
        self.lost = True
        with self.assertRaises(RuntimeError):
            self.client.create(requests=requests(1))
        self.client.create(requests=requests(1))
        self.assertEqual(self.created, 1)
        self.assertEqual(len(self.files), 1)

    def test_ambiguous_never_resubmits(self):
        self.lost = True
        with self.assertRaises(RuntimeError):
            self.client.create(requests=requests(1))
        self.jobs.clear()
        with self.assertRaisesRegex(RuntimeError, "Unconfirmed"):
            self.client.create(requests=requests(1))
        self.assertEqual(self.created, 1)

    def test_rate_limit_resumes_uploaded_file(self):
        self.fail = True
        class RateLimitError(RuntimeError):
            def __init__(self, msg, response, body):
                assert response.status_code == 429 and not response.request.headers.get("Authorization")
                super().__init__(msg)
        sdk = SimpleNamespace(RateLimitError=RateLimitError)
        with patch.dict(sys.modules, anthropic=sdk), self.assertRaisesRegex(RateLimitError, "HTTP 429$"):
            self.client.create(requests=requests())
        self.client.create(requests=requests())
        self.assertEqual(len(self.files), 2)
        self.assertEqual(len(self.jobs), 2)
        self.assertEqual(self.created, 3)

    def reject(self, code):
        self.jobs["batch_0"].update(status="failed", output_file_id=None, request_counts=None,
                                    errors={"data": [{"code": code}]})

    def test_async_token_queue_recovery(self):
        bid = self.client.create(requests=requests(2)).id
        self.reject("token_limit_exceeded")
        with patch.object(b.time, "time", return_value=100):
            self.assertEqual(self.client.retrieve(bid).processing_status, "in_progress")
            self.assertEqual(self.created, 1)
        with patch.object(b.time, "time", return_value=191):
            self.assertEqual(b.LunaBatches().retrieve(bid).processing_status, "in_progress")
            self.assertEqual(self.created, 2)
            self.assertEqual(len(self.files), 1)
        self.assertEqual(self.client.retrieve(bid).processing_status, "ended")
        self.assertEqual(len(list(self.client.results(bid))), 2)

    def test_queue_cancellation_and_permanent_errors(self):
        bid = self.client.create(requests=requests(2)).id
        self.reject("context_length_exceeded")
        self.assertEqual(self.client.retrieve(bid).request_counts.errored, 2)
        self.reject("token_limit_exceeded")
        self.jobs["batch_0"]["request_counts"] = {"completed": 1}
        self.assertEqual(self.client.retrieve(bid).processing_status, "ended")
        self.reject("token_limit_exceeded")
        self.client.cancel(bid)
        self.assertEqual(self.client.retrieve(bid).request_counts.canceled, 2)
        self.assertEqual(self.created, 1)

    def test_cancellation(self):
        self.status = "in_progress"
        bid = self.client.create(requests=requests()).id
        self.assertEqual(self.client.retrieve(bid).request_counts.processing, 3)
        with self.assertRaises(RuntimeError):
            list(self.client.results(bid))
        self.client.cancel(bid)
        self.assertEqual(self.client.retrieve(bid).request_counts.canceled, 3)
        self.assertEqual([row.result.type for row in self.client.results(bid)], ["canceled"] * 3)

    def test_error_file(self):
        bid = self.client.create(requests=requests(2)).id
        self.jobs["batch_0"].update(error_file_id="errors", request_counts=dict(total=2, completed=1, failed=1))
        self.files["file-0"].pop(0)
        self.assertEqual(self.client.retrieve(bid).request_counts.errored, 1)
        self.assertEqual([row.result.type for row in self.client.results(bid)], ["succeeded", "errored"])

    def test_duplicate_missing_wrong_model_or_unexpected(self):
        bid = self.client.create(requests=requests(2)).id
        for self.corrupt in ("duplicate", "missing", "other", "model"):
            with self.assertRaises(RuntimeError):
                list(self.client.results(bid))

    def test_preflight(self):
        for data in [[], requests() + requests(1), requests(1) + requests(2, "gpt-6-luna")[1:]]:
            with self.assertRaises(ValueError):
                self.client.create(requests=data)
        with self.assertRaises(ValueError):
            self.client.retrieve("../other")
        self.assertFalse(self.files)


if __name__ == "__main__":
    unittest.main()
