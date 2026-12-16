"""Single-writer Responses client with an on-disk request journal for the SDF transition."""
import hashlib
import json
import os
import random
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

from local_ct import luna_batch as b, provider
from local_ct.sdf_cancel import ROOT, read, require


def digest(body):
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",",":")).encode()).hexdigest()


def locate(cid):
    require(re.fullmatch(r"[jm]_[0-9a-f]{62}", cid), "Invalid transport ID")
    return ROOT/"direct"/cid[2:4]/(cid+".json")


def saved(cid):
    result = read(locate(cid))
    require(result["custom_id"] == cid and result["response"]["status_code"] == 200, "Damaged direct result")
    return result


class Direct:
    def __init__(self, workers):
        self.client = b._client()
        self.workers = workers
        self.lock = threading.Lock()
        self.pause = 0.
        self.stats = Counter()
        self.halt = threading.Event()

    def request(self, item):
        cid = item["custom_id"]
        path = locate(cid)
        body = b.payload(item["params"])
        require(body["model"] == (provider.SOL if cid.startswith("m_") else provider.TERRA), "Wrong model")
        require(body["reasoning"]["effort"] == "low", "Unexpected effort")
        fingerprint = digest(body)
        if path.is_file():
            require(saved(cid)["payload_digest"] == fingerprint, "Cached request changed")
            stale = path.with_suffix(".sent")
            if stale.exists():
                require(read(stale)["digest"] == fingerprint, "Conflicting prior claim")
                stale.unlink()
            return "reused"
        if self.halt.is_set():
            return "paused"
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        claim = path.with_suffix(".sent")
        # An interrupted POST is never replayed on a guess.
        for attempt in range(24):
            while self.pause > time.monotonic():
                time.sleep(max(0, self.pause-time.monotonic()))
            if self.halt.is_set():
                return "paused"
            with claim.open("x") as f:
                json.dump(dict(digest=fingerprint, time=time.time()),f)
                f.flush()
                os.fsync(f.fileno())
            resp = self.client.post("responses", json=body, headers={"X-Client-Request-Id":"sdf-"+cid})
            if resp.status_code == 429:
                claim.unlink()
                code = (resp.json().get("error") or {}).get("code")
                if code in ("insufficient_quota", "billing_hard_limit_reached"):
                    self.halt.set()
                    raise RuntimeError("SDF billing limit")
                with self.lock:
                    self.pause = max(self.pause, time.monotonic()+min(45,2**min(6,attempt))+random.random())
                continue
            if resp.status_code != 200:
                if resp.status_code in (400,401,403,404,422):
                    claim.unlink()
                raise RuntimeError("Responses HTTP "+str(resp.status_code))
            raw = resp.json()
            record = dict(custom_id=cid, payload_digest=fingerprint,
                          response=dict(status_code=200,body=raw), error=None)
            b._save(path,record)
            claim.unlink()
            provider.record_usage(raw, batch=False)
            b._row(cid,record,body["model"],False)  # validate model, preserve nonconforming judgments
            return "received"
        raise RuntimeError("Too many rate limits")

    def fill(self, items, label):
        require(len(items) == len({i["custom_id"] for i in items}),"Duplicate live task")
        if not items:
            return
        done = 0
        print(time.strftime("%T"),label,"scheduled",len(items),flush=True)
        errors = []
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            jobs = {pool.submit(self.request, it):it["custom_id"] for it in items}
            for task in as_completed(jobs):
                try:
                    status = task.result()
                    self.stats[status] += 1
                except Exception as exc:
                    errors.append((jobs[task],type(exc).__name__))
                    info = str(exc)[:90] if isinstance(exc,RuntimeError) else type(exc).__name__
                    print("Inspect",jobs[task][:14],info,flush=True)
                    if len(errors)>=4 or info in ("SDF billing limit","Responses HTTP 401"):
                        self.halt.set()
                    continue
                done += 1
                if done%250==0 or done==len(items):
                    print(time.strftime("%T"),label,done,len(items),dict(self.stats),flush=True)
        if errors:
            b._save(ROOT/"inspect.json",dict(errors=errors))
            raise RuntimeError("Inspect failed calls. No uncertain POST was retried.")

