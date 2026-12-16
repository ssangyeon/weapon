"""OpenAI Batch facade for the character trainer's messages.batches interface."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import tempfile
import time
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace as NS

import httpx

from local_ct.luna_transport import message, payload
from local_ct.provider import ROOT, record_usage, require_key

ENDPOINT = "/v1/responses"
LIMIT = 180_000_000
ROWS = 50_000
QUEUE_ERRORS = {"token_limit_exceeded", "enqueued_token_limit_exceeded", "batch_queue_limit_exceeded"}
TERMINAL = {"completed", "expired", "cancelled", "failed"}


def _client():
    return httpx.Client(base_url="https://api.openai.com/v1/", trust_env=False, follow_redirects=False,
                        timeout=httpx.Timeout(600, connect=20), headers={"Authorization": "Bearer " + require_key()})


def _root():
    d = ROOT / "runtime" / "luna-batches"
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    if d.is_symlink() or d.stat().st_uid != os.geteuid() or d.stat().st_mode & 0o077:
        raise PermissionError("Use a private runtime/luna-batches directory")
    return d


def _receipt(bid):
    if not re.fullmatch(r"luna_[0-9a-f]{64}", bid):
        raise ValueError("Unknown local batch ID")
    return _root() / (bid + ".json")


def _save(path, state):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(state, f, separators=(",", ":"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)
    fd = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def _lock(path):
    with path.with_suffix(".lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def _remote_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,200}", value):
        raise ValueError("Invalid remote identifier")
    return value


class BatchHTTPError(RuntimeError):
    def __init__(self, code):
        self.status_code = code
        super().__init__(f"OpenAI Batch HTTP {code}")


def _request(client, method, path, *, dest=None, **kwargs):
    # Only GET requests can be replayed after an ambiguous outcome. Never log provider error bodies.
    for attempt in range(4 if method == "GET" else 1):
        try:
            with client.stream(method, path, **kwargs) as r:
                if not r.is_success:
                    code = None
                    if method == "POST" and r.status_code in (400, 429):
                        try:
                            code = json.loads(r.read())["error"]["code"]
                        except (ValueError, TypeError, KeyError):
                            pass
                    if code in ("insufficient_quota", "billing_hard_limit_reached"):
                        raise BatchHTTPError(402)
                    raise BatchHTTPError(429 if code in QUEUE_ERRORS else r.status_code)
                if dest is None:
                    return json.loads(r.read())
                dest.seek(0)
                dest.truncate()
                for block in r.iter_bytes():
                    dest.write(block)
                dest.seek(0)
                return
        except (httpx.HTTPError, BatchHTTPError, ValueError) as exc:
            if isinstance(exc, BatchHTTPError) and exc.status_code < 500 and exc.status_code not in (408, 429):
                raise
            if method != "GET" or attempt == 3:
                if isinstance(exc, BatchHTTPError):
                    raise
                raise RuntimeError(f"OpenAI Batch {method} failed ({type(exc).__name__})") from None
            time.sleep(2**attempt)


def _files(requests, stack):
    """Validate all requests before submission, writing only unlinked private input files."""
    chunks, handles, seen = [], [], set()
    digest = hashlib.sha256()
    model = None
    for item in requests:
        cid = item["custom_id"]
        if not isinstance(cid, str) or not cid.strip() or cid in seen:
            raise ValueError("Missing or duplicate custom_id")
        seen.add(cid)
        body = payload(item["params"])
        if model is not None and model != body["model"]:
            raise ValueError("Batch requests must have the same model")
        model = body["model"]
        row = dict(custom_id=cid, method="POST", url=ENDPOINT, body=body)
        line = (json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n").encode()
        if len(line) > LIMIT:
            raise ValueError("One request exceeds the batch input file limit")
        if not chunks or len(chunks[-1]["ids"]) >= ROWS or handles[-1].tell() + len(line) > LIMIT:
            handles.append(stack.enter_context(tempfile.TemporaryFile(dir=_root())))
            chunks.append(dict(ids=[]))
        chunks[-1]["ids"].append(cid)
        handles[-1].write(line)
        digest.update(line)
    if not chunks:
        raise ValueError("Empty batch")
    return "luna_" + digest.hexdigest(), dict(model=model, parts=chunks), handles


def _reconcile(client, part, tag):
    # Recover an accepted create whose HTTP response or local receipt was lost.
    params = {"limit": 100}
    while True:
        page = _request(client, "GET", "batches", params=params)
        for b in page["data"]:
            if (b.get("metadata") or {}).get("ct_part") == tag and b.get("input_file_id") == part["file"]:
                return _remote_id(b["id"])
        if not page.get("has_more"):
            raise RuntimeError("Unconfirmed batch submission. Check the remote batch list before any new submission.")
        after = _remote_id(page["data"][-1]["id"])
        if after == params.get("after"):
            raise RuntimeError("Batch pagination did not advance")
        params["after"] = after


def _submit(client, path, state, index, handle):
    part = state["parts"][index]
    if "batch" in part:
        return
    if "file" not in part:
        handle.seek(0)
        result = _request(client, "POST", "files", data={"purpose": "batch"},
                          files={"file": ("requests.jsonl", handle, "application/jsonl")})
        part["file"] = _remote_id(result["id"])
        _save(path, state)
    _start(client, path, state, part, f"{path.stem}_{index}")


def _start(client, path, state, part, tag):
    if part.get("sending"):
        part["batch"] = _reconcile(client, part, tag)
    else:
        part["sending"] = True
        _save(path, state)
        data = dict(input_file_id=part["file"], endpoint=ENDPOINT, completion_window="24h", metadata={"ct_part": tag})
        try:
            result = _request(client, "POST", "batches", json=data)
        except BatchHTTPError as e:
            if 400 <= e.status_code < 500 and e.status_code not in (408, 409):
                part.pop("sending")
                _save(path, state)
            raise
        part["batch"] = _remote_id(result["id"])
    part.pop("sending", None)
    _save(path, state)


def _queue_rejected(b):
    errors = (b.get("errors") or {}).get("data") or []
    counts = b.get("request_counts") or {}
    return (b["status"] == "failed" and not b.get("output_file_id") and not b.get("error_file_id")
            and not counts.get("completed") and not counts.get("failed") and bool(errors)
            and all(e.get("code") in QUEUE_ERRORS for e in errors))


def _defer_or_retry(client, path, state, part, b):
    # A full token queue can be reported *after* upload, as a failed validation.
    # Reuse the same file only for that precise no-work outcome. Never retry a
    # context-length failure, a partially processed batch or a cancellation.
    now = int(time.time())
    if now - part.setdefault("queue_since", now) >= 86400:
        raise RuntimeError("Batch token queue remained full for 24 hours")
    if "retry_at" not in part:
        part["retry_at"] = now + 90
        _save(path, state)
    elif now >= part["retry_at"]:
        pending = part.setdefault("replacement", {"file": part["file"]})
        if "batch" not in pending:
            try:
                _start(client, path, state, pending, path.stem + "_" + part["batch"])
            except BatchHTTPError as exc:
                if exc.status_code != 429:
                    raise
                part["retry_at"] = now + 90
                _save(path, state)
        if "batch" in pending:
            part.setdefault("queue_rejections", []).append(part["batch"])
            part["batch"] = pending["batch"]
            del part["replacement"], part["retry_at"]
            _save(path, state)
    return dict(b, status="validating", request_counts={})


def _rate_limit():
    # The calling document scripts and judge runner already have rate-limit backoff.
    # No original request headers or rejected payload are copied into the exception.
    import anthropic

    response = httpx.Response(429, request=httpx.Request("POST", "https://api.openai.com/v1/batches"))
    return anthropic.RateLimitError("OpenAI Batch HTTP 429", response=response, body=None)


def _status(client, batch_id):
    state = json.loads(_receipt(batch_id).read_text())
    rows = []
    for part in state["parts"]:
        remote = _remote_id(part["batch"])
        b = _request(client, "GET", "batches/" + remote)
        if b["id"] != remote or b.get("input_file_id", part["file"]) != part["file"]:
            raise RuntimeError("Mismatched batch receipt")
        if b["status"] not in TERMINAL | {"validating", "in_progress", "finalizing", "cancelling"}:
            raise RuntimeError("Unknown remote batch status")
        rows.append((part, b))
    return state, rows


def _summary(batch_id, rows):
    counts = dict(succeeded=0, errored=0, canceled=0, expired=0, processing=0)
    ended = all(b["status"] in TERMINAL for _, b in rows)
    ends = []
    for part, b in rows:
        status = b["status"]
        c = b.get("request_counts") or {}
        ok, bad = c.get("completed", 0), c.get("failed", 0)
        total = len(part["ids"])
        if c.get("total") not in (None, 0, total) or min(ok, bad) < 0 or ok + bad > total:
            raise RuntimeError("Inconsistent batch request counts")
        counts["succeeded"] += ok
        counts["errored"] += bad
        key = {"cancelled": "canceled", "expired": "expired", "failed": "errored", "completed": "errored"}
        counts[key.get(status, "processing")] += total - ok - bad
        ends.append(b.get(status + "_at") or 0)
    return NS(id=batch_id, processing_status="ended" if ended else "in_progress", request_counts=NS(**counts),
              created_at=min(b.get("created_at") or 0 for _, b in rows), ended_at=(max(ends) or None) if ended else None)


def _row(cid, record, model, log):
    response = record.get("response") or {}
    raw = response.get("body") or {}
    if raw.get("usage") and log:
        record_usage(raw, batch=True)
    if record.get("error") or response.get("status_code") != 200 or raw.get("error"):
        return NS(custom_id=cid, result=NS(type="errored", error="OpenAI batch request failed", message=None))
    if raw.get("model") != model and not re.fullmatch(re.escape(model) + r"-\d{4}-\d\d-\d\d", raw.get("model") or ""):
        raise RuntimeError("Batch response model mismatch")
    try:
        msg = message(raw)
    except (ValueError, RuntimeError, KeyError, TypeError):
        return NS(custom_id=cid, result=NS(type="errored", error="Invalid model response", message=None))
    return NS(custom_id=cid, result=NS(type="succeeded", message=msg))


class LunaBatches:
    def create(self, *, requests):
        with ExitStack() as stack:
            bid, plan, handles = _files(requests, stack)
            path = _receipt(bid)
            with _lock(path), _client() as client:
                state = json.loads(path.read_text()) if path.exists() else plan
                if (state["model"] != plan["model"] or
                        [p["ids"] for p in state["parts"]] != [p["ids"] for p in plan["parts"]]):
                    raise RuntimeError("Batch plan and receipt disagree")
                for i, f in enumerate(handles):
                    try:
                        _submit(client, path, state, i, f)
                    except BatchHTTPError as exc:
                        if exc.status_code == 429:
                            raise _rate_limit() from None
                        raise
                return NS(id=bid)

    def retrieve(self, batch_id):
        path = _receipt(batch_id)
        with _lock(path), _client() as client:
            state, rows = _status(client, batch_id)
            current = []
            for part, b in rows:
                if _queue_rejected(b):
                    b = (dict(b, status="cancelled") if state.get("cancelled") else
                         _defer_or_retry(client, path, state, part, b))
                current.append((part, b))
            return _summary(batch_id, current)

    def cancel(self, batch_id):
        path = _receipt(batch_id)
        with _lock(path), _client() as client:
            state, rows = _status(client, batch_id)
            state["cancelled"] = True
            _save(path, state)
            for part, b in rows:
                pending = part.get("replacement") or {}
                if pending.get("batch") or pending.get("sending"):
                    remote = pending.get("batch") or _reconcile(client, pending, path.stem + "_" + part["batch"])
                    _request(client, "POST", "batches/" + remote + "/cancel")
                if b["status"] not in TERMINAL | {"cancelling"}:
                    _request(client, "POST", "batches/" + part["batch"] + "/cancel")

    def results(self, batch_id):
        path = _receipt(batch_id)
        with _lock(path), _client() as client:
            state, parts = _status(client, batch_id)
            if not all(b["status"] in TERMINAL for _, b in parts):
                raise RuntimeError("Batch is still processing")
            for part, b in parts:
                if _queue_rejected(b):
                    if not state.get("cancelled"):
                        raise RuntimeError("Batch is waiting for token capacity. Poll before retrieving results.")
                    b = dict(b, status="cancelled")
                missing = set(part["ids"])
                for key in ("output_file_id", "error_file_id"):
                    if not b.get(key):
                        continue
                    with tempfile.TemporaryFile(dir=path.parent) as f:
                        _request(client, "GET", "files/" + _remote_id(b[key]) + "/content", dest=f)
                        for line in f:
                            if not line.strip():
                                continue
                            record = json.loads(line)
                            cid = record["custom_id"]
                            if cid not in missing:
                                raise RuntimeError("Duplicate or unknown result custom_id")
                            missing.remove(cid)
                            yield _row(cid, record, state["model"], not part.get("logged"))
                if missing and b["status"] == "completed":
                    raise RuntimeError(f"Batch omitted {len(missing)} result IDs")
                for cid in sorted(missing):
                    kind = {"expired": "expired", "cancelled": "canceled"}.get(b["status"], "errored")
                    yield NS(custom_id=cid, result=NS(type=kind, error="Batch " + b["status"], message=None))
                if not part.get("logged"):
                    part["logged"] = True
                    _save(path, state)
