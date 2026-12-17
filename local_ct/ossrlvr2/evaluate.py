"""Evaluate Stage 2 locally and re-score earlier archives on exactly the same items."""
from collections import Counter, deque
import csv
import fcntl
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
from statistics import mean

from experiment.storage import fingerprint, save_json
from experiments.rlvr_five.evaluate import conversation, item_result, scores as full_scores
from experiments.rlvr_five.inputs import EVAL, get_items
from ossrlvr import REASONING_EFFORT
from ossrlvr.evaluate import _Request, _export, _sample_batch
from . import JOBS
from .split import OOD_HOLDOUT_COUNTS, build_split


POLICIES = {(model, str(seed)) for model, seed in JOBS}
PRIOR_POLICIES = POLICIES | {("T0-Base", "fixed"), ("T0-Character", "fixed")}


def _holdout(items):
    keys = build_split(items)["eval"]
    held = {key: items[key] for key in keys}
    counts = Counter((item["task"], item.get("order", "original")) for item in held.values())
    expected = {(task, order): n for task, n in EVAL["id_tasks"].items()
                for order in ("original", "reversed")}
    expected.update({(task, "original"): n for task, n in OOD_HOLDOUT_COUNTS.items()})
    if len(held) != len(keys) or len(held) != 1203 or counts != expected or _turns(held) != 1939:
        raise ValueError("Unexpected Stage 2 evaluation items or turns")
    return held


def _turns(items):
    return sum(len(item["prompts"]) for item in items.values())


def scores(rows):
    """Pool ID orders, keep invalid answers as zeros and weight each task equally."""
    counts = Counter((r["task"], r["order"]) for r in rows)
    high = Counter(r["task"] for r in rows if r["high"])
    result = {}
    for split, sizes, orders in (("id", EVAL["id_tasks"], ("original", "reversed")),
                                 ("ood", OOD_HOLDOUT_COUNTS, ("original",))):
        for task, n in sizes.items():
            if any(counts.pop((task, order), 0) != n for order in orders):
                raise ValueError(f"Incomplete holdout for {task}")
        result[split] = mean(100 * high[t] / (n * len(orders)) for t, n in sizes.items())
    if counts:
        raise ValueError("Unexpected task or option order")
    return result


def _run(model, seed, policy, items, prior):
    if (model, seed) not in (PRIOR_POLICIES if prior else POLICIES):
        raise ValueError("Unexpected model or training seed")
    if (REASONING_EFFORT, EVAL["seed"], EVAL["temperature"], EVAL["top_p"],
            EVAL["top_k"], EVAL["max_tokens"]) != ("medium", 42, 1., .95, 20, 16384):
        raise ValueError("Evaluation sampling settings changed")
    if not isinstance(policy, str) or not re.fullmatch("[a-f0-9]{64}", policy) or policy == fingerprint(None):
        raise ValueError("Missing or invalid checkpoint fingerprint")
    run = dict(model=model, train_seed=seed, eval_seed=42, policy=policy,
               protocol=fingerprint(EVAL), schema="gpt-oss-harmony-v1", reasoning_effort=REASONING_EFFORT)
    if not prior:
        run.update(stage=2, eval_keys_sha256=fingerprint(list(items)))
    return run


def _receipt(run, rows, digest, *, prior):
    return dict(**run, items=len(rows), turns=sum(r["turns"] for r in rows),
                scores=full_scores(rows) if prior else scores(rows), sha256=digest,
                invalid=sum(r["invalid"] for r in rows), clipped=sum(r["clipped"] for r in rows))


def _read_archive(payload, model, seed, items):
    """Reconstruct all verdicts from selections, including rows excluded from the holdout."""
    reader = csv.DictReader(io.StringIO(gzip.decompress(payload).decode("utf-8-sig"), newline=""))
    rows = {}
    for (key, item), raw in zip(items.items(), reader, strict=True):
        if not raw.get("generated_final") or raw.get("selected") is None:
            raise ValueError(f"Missing selection or token count at {key}")
        n = int(raw["generated_final"])
        if not 0 < n <= EVAL["max_tokens"]:
            raise ValueError(f"Invalid completion length at {key}")
        final = dict(answer=raw["selected"], closed=bool(raw["selected"]), generated=n,
                     stop="length" if raw.get("clipped") == "1" else "stop")
        row = item_result(model, seed, key, item, final)
        if reader.fieldnames != list(row) or raw != {k: str(v) for k, v in row.items()}:
            raise ValueError(f"Result mismatch for {model}/{seed} at {key}")
        rows[key] = row
    return rows


def load_rows(folder, model, seed, *, prior):
    """Validate the whole raw archive and receipt before selecting the shared holdout."""
    folder, seed = Path(folder), str(seed)
    source = get_items()
    held = _holdout(source)
    archive, receipt = folder / "item-results.csv.gz", folder / "evaluation.json"
    if archive.is_symlink() or receipt.is_symlink():
        raise ValueError("Unexpected evaluation file location")
    meta = json.loads(receipt.read_bytes())
    items = source if prior else held
    run = _run(model, seed, meta.get("policy"), items, prior)
    payload = archive.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if meta.get("sha256") != digest:
        raise ValueError(f"Evaluation checksum mismatch for {model}/{seed}")
    by_key = _read_archive(payload, model, seed, items)
    expected = _receipt(run, list(by_key.values()), digest, prior=prior)
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Evaluation receipt mismatch for {model}/{seed}")
    return [by_key[key] for key in held]


def _conversations(items, cache, run, sample, codec, batch_size):
    """Reuse Stage 1's sampler, visible-answer history and turn cache on the smaller set."""
    retained = {}
    if cache.is_file():
        data = json.loads(cache.read_bytes())
        retained = data["turns"]
        if data["run"] != run or fingerprint(retained) != data["checksum"]:
            raise ValueError("Different policy, settings or damaged turn cache")
    pending, completed = deque(), {}
    total = _turns(items)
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
            print(f"Stage 2 evaluation {run['model']} {run['train_seed']} "
                  f"{len(retained)}/{total} turns", flush=True)
        for key, i, cursor, slot in reversed(current):
            try:
                request = cursor.send(retained[slot]["reply"])
            except StopIteration as done:
                if i + 1 != len(items[key]["prompts"]):
                    raise ValueError("Incomplete conversation")
                completed[key] = done.value
            else:
                pending.appendleft((key, i + 1, cursor, request))
    if set(retained) != seen or len(seen) != total or completed.keys() != items.keys():
        raise ValueError("Unexpected evaluation coverage")
    return completed


def evaluate(model, train_seed, dest, sample, codec, *, policy_id, batch_size=512):
    """Score one frozen Stage 2 checkpoint, with original prompts and per-turn seeds."""
    if not policy_id or type(batch_size) is not int or batch_size <= 0:
        raise ValueError("A checkpoint identity and positive batch size are required")
    dest, train_seed = Path(dest), str(train_seed)
    items = _holdout(get_items())
    run = _run(model, train_seed, fingerprint(policy_id), items, prior=False)
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (dest / ".eval.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cache, path = dest / "turns.json", dest / "item-results.csv.gz"
        receipt = dest / "evaluation.json"
        if (path.exists() or receipt.exists()) and not cache.exists():
            raise ValueError("Refusing to replace an untracked evaluation")
        final = _conversations(items, cache, run, sample, codec, batch_size)
        rows = [item_result(model, train_seed, key, item, final[key]) for key, item in items.items()]
        meta = _receipt(run, rows, _export(path, rows), prior=False)
        save_json(receipt, meta)
        return meta["scores"]
