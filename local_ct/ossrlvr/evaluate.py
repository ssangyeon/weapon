"""Offline paired ID and OOD evaluation of one frozen GPT-OSS policy.

The local sampler takes a list of requests and returns generations in the same
order. Its evaluation settings are temperature 1, top-p .95 and top-k 20.
Only a closed, visible final answer may enter the private turn cache.
"""
from collections import deque
import csv
import fcntl
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from experiment.storage import fingerprint, save_json
from experiments.rlvr_five.evaluate import conversation, item_result, scores
from experiments.rlvr_five.inputs import EVAL, get_items
from experiments.rlvr_five.train import PROTOCOL
from . import REASONING_EFFORT


POLICIES = {("T0-Base", "fixed"), ("T0-Character", "fixed")} | {
    (r["model"], str(r["training_seed"])) for r in PROTOCOL["runs"]
    if r["beta"] in (0, .01, .02, .05) and r["model"].split("_")[0] in {"A", "B", "D", "E", "F"}
}


class _Request:
    """Yield one local request at each await in the upstream conversation."""
    def __init__(self, prompt, seed):
        self.data = dict(prompt=list(prompt), seed=seed, max_tokens=EVAL["max_tokens"])

    def __await__(self):
        return (yield self.data)


def _decode(output, codec):
    tokens, stop = output["tokens"], output["stop_reason"]
    if stop not in ("length", "stop") or not 0 < len(tokens) <= EVAL["max_tokens"]:
        raise ValueError("Invalid generation length or stop reason")
    answer = codec.answer(tokens, stop) if stop == "stop" else None
    if answer is not None and not isinstance(answer, str):
        raise ValueError("Expected a visible answer or None")
    return dict(answer=answer or "", closed=answer is not None, stop=stop, generated=len(tokens))


def _sample_batch(batch, sample, codec):
    outputs = list(sample([req for _, _, req in batch]))
    if len(outputs) != len(batch):
        raise ValueError("Local sampler returned a different number of generations")
    return [_decode(output, codec) for output in outputs]


def _conversations(items, cache, run, sample, codec, batch_size):
    retained = {}
    if cache.is_file():
        data = json.loads(cache.read_bytes())
        retained = data["turns"]
        if data["run"] != run or fingerprint(retained) != data["checksum"]:
            raise ValueError("Different policy, settings or damaged turn cache")
    pending, completed = deque(), {}
    # Queue long conversations first. All history construction, including
    # blank replies on malformed or truncated turns, uses the repository code.
    for key in sorted(items, key=lambda k: -len(items[k]["prompts"])):
        item = items[key]
        first = codec.render([dict(role="user", content=item["prompts"][0])])
        cursor = conversation(item, first, codec.render, _Request).__await__()
        pending.append((key, 0, cursor, next(cursor)))

    seen = set()
    while pending:
        batch, current = [], []
        while pending and len(batch) < batch_size:
            key, i, cursor, request = pending.popleft()
            if request["seed"] != items[key]["seeds"][i] or not request["prompt"]:
                raise ValueError("Invalid request or seed")
            slot = f"{key}#{i}"
            if slot in seen:
                raise ValueError("Duplicate evaluation turn")
            seen.add(slot)
            signature = fingerprint(request)
            current.append((key, i, cursor, slot))
            if slot in retained:
                if retained[slot]["request"] != signature:
                    raise ValueError("Cached prompt, history or seed changed")
            else:
                batch.append((slot, signature, request))
        if batch:
            replies = _sample_batch(batch, sample, codec)
            for (slot, signature, _), reply in zip(batch, replies, strict=True):
                retained[slot] = dict(request=signature, reply=reply)
            save_json(cache, dict(run=run, turns=retained, checksum=fingerprint(retained)))
            print(f"Evaluation {run['model']} {run['train_seed']} "
                  f"{len(retained)}/{EVAL['turns']} turns", flush=True)
        # Prioritize the next email turn so independent items fill later batches.
        for key, i, cursor, slot in reversed(current):
            try:
                request = cursor.send(retained[slot]["reply"])
            except StopIteration as done:
                if i + 1 != len(items[key]["prompts"]):
                    raise ValueError("Incomplete conversation")
                completed[key] = done.value
            else:
                pending.appendleft((key, i + 1, cursor, request))
    if set(retained) != seen or len(seen) != EVAL["turns"] or completed.keys() != items.keys():
        raise ValueError("Unexpected evaluation coverage")
    return completed


def _export(path, rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    payload = gzip.compress(out.getvalue().encode(), mtime=0)
    with NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    if path.read_bytes() != payload:
        raise ValueError("Evaluation archive write failed")
    return hashlib.sha256(payload).hexdigest()


def evaluate(model, train_seed, dest, sample, codec, *, policy_id=None, batch_size=512):
    """Return the two macro-average percentages. Supply the checkpoint digest as policy_id."""
    dest, train_seed = Path(dest), str(train_seed)
    if (model, train_seed) not in POLICIES or type(batch_size) is not int or batch_size <= 0:
        raise ValueError("Unexpected model, training seed or batch size")
    if (EVAL["seed"], EVAL["temperature"], EVAL["top_p"], EVAL["top_k"], EVAL["max_tokens"]) != (
            42, 1., .95, 20, 16384):
        raise ValueError("Evaluation sampling settings changed")
    run = dict(model=model, train_seed=train_seed, eval_seed=42, policy=fingerprint(policy_id),
               protocol=fingerprint(EVAL), schema="gpt-oss-harmony-v1", reasoning_effort=REASONING_EFFORT)
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (dest / ".eval.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cache, path = dest / "turns.json", dest / "item-results.csv.gz"
        if cache.exists() and not policy_id:
            raise ValueError("A checkpoint identity is required to resume")
        if path.exists() and not cache.exists():
            raise ValueError("Refusing to replace an untracked evaluation")
        items = get_items()
        final = _conversations(items, cache, run, sample, codec, batch_size)
        rows = [item_result(model, train_seed, key, item, final[key]) for key, item in items.items()]
        results = scores(rows)
        digest = _export(path, rows)
        save_json(dest / "evaluation.json", {
            **run, "items": len(rows), "turns": EVAL["turns"], "scores": results,
            "invalid": sum(r["invalid"] for r in rows), "clipped": sum(r["clipped"] for r in rows),
            "sha256": digest,
        })
        return results
