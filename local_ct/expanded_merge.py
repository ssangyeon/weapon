"""Validate both SDF runs and materialize the original s4 inputs. No API or GPU access.

Run from the checkout with python -m local_ct.expanded_merge. The final summary
is the commit marker. Re-running rechecks all inputs and repairs missing files
without altering either upstream run or replacing an already committed dataset.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import tempfile
from contextlib import ExitStack
from itertools import zip_longest
from pathlib import Path

ARM = "local_value_grounded"
BASE = Path("results/documents/scripts")
EXTRA = Path("results/documents/extra37500/scripts")
OUT = Path("results/documents/combined55500")
SCAFFOLD = BASE / "s1_scaffold" / ARM
FULL = SCAFFOLD / "future_documents_manifest.jsonl"
PARTS = ((BASE, "top18000", 18000), (EXTRA, "extra37500", 37500))
MODEL = "gpt-6.2-sol"
JUDGE = "gpt-6.1-terra"
VERSION = "constitution_attribution_v2"
SPEC = "1704c0a6e7494b536cf27fdc6ed3321d30cd481593da404842f5b0dd78e218da"
FILES = ("documents", "accepted_ids", "judgments")
DOC_FIELDS = "manifest_id arm idea_id domain_id domain subdomain_id assertion_id type_id doc_type complete content"
VERDICT_FIELDS = "manifest_id arm content_sha256 judge_model judge_version assertion_present constitution_consistent judge_error passes"
GATES = dict(complete=True, all_chunks_submitted=True, all_chunks_ended=True, all_chunks_collected=True)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(row, **expected):
    for key, value in expected.items():
        if key not in row or row[key] != value or (isinstance(value, bool) and row[key] is not value):
            raise ValueError(f"SDF verification mismatch for {key}")


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open("rb") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical(row):
    return digest(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def paths(root, suffix):
    return (
        root / "s2a_subsample_manifests" / ARM / f"{ARM}_manifest_{suffix}.jsonl",
        root / "s2_generate_documents" / ARM,
        root / "s3_judge_documents" / ARM,
    )


def snapshot():
    from local_ct.terra_ranges import CUT
    files = [FULL, SCAFFOLD / "summary.json"]
    if CUT.is_file():
        files.append(CUT)
    for root, suffix, _ in PARTS:
        manifest, gen, judge = paths(root, suffix)
        files.extend((manifest, manifest.parent / "summary.json"))
        files.extend(gen / name for name in (
            "submission_receipt.json", "document_batches.json", "verification_summary.json", "documents.jsonl"
        ))
        files.extend(judge / name for name in (
            "judge_receipt.json", "judge_manifest.jsonl", "judge_batches.json", "verification_summary.json",
            "accepted_ids.jsonl", "judgments.jsonl"
        ))
    return {str(path): sha(path) for path in files}


def ranked_manifest(hashes):
    total = sum(n for _, _, n in PARTS)
    check(read(SCAFFOLD / "summary.json"), arm=ARM, model=MODEL, spec_sha256=SPEC, n_manifest_entries=total)
    top = paths(*PARTS[0][:2])[0]
    sub = read(top.parent / "summary.json")
    check(sub, shuffle_seed=42, keep=PARTS[0][2])
    check(sub["arms"][ARM], source_sha256=hashes[str(FULL)], kept_sha256=hashes[str(top)],
          source_entries=total, kept_entries=PARTS[0][2])
    extra = paths(*PARTS[1][:2])[0]
    check(read(extra.parent / "summary.json"), arm=ARM, shuffle_seed=42, overlap=0,
          source_sha256=hashes[str(FULL)], base_sha256=hashes[str(top)],
          kept_sha256=hashes[str(extra)], kept_entries=PARTS[1][2])
    entries = {}
    for row in rows(FULL):
        check(row, arm=ARM)
        mid = row["manifest_id"]
        require(isinstance(mid, str) and mid and mid not in entries, "Invalid or duplicate scaffold ID")
        entries[mid] = canonical(row)
    require(len(entries) == total, "Unexpected scaffold size")
    # Same salt and seed as s4_build_corpora.shuffle_key, without importing the tokenizer stack.
    order = sorted(entries, key=lambda mid: digest("harmless_constitution_sdf_v1\0" + "42\0" + mid))
    return entries, order


def batch_ids(path, config, count):
    state = read(path)
    check(state["config"], **config)
    ids = []
    from local_ct.terra_ranges import ranges
    bounds = ranges(path.parent, count, config["batch_size"])
    for chunk, (start, end) in zip(state["chunks"], bounds, strict=True):
        check(chunk, start=start, end=end, request_count=end - start, status="ended", collected=True)
        require(end > start and chunk["batch_id"], "Invalid batch coverage")
        ids.extend([chunk["batch_id"]] * (end - start))
    require(len(ids) == count, "Missing collected batches")
    return ids


def receipts(manifest, gen, judge, n, hashes):
    common = {ARM + "_spec_sha256": SPEC, "luna_effort": "low", "temperature_sent": False}
    generation = dict(common, model=MODEL, temperature=1.0, batch_size=5000, max_output_tokens=8000)
    generation[ARM + "_manifest_sha256"] = hashes[str(manifest)]
    check(read(gen / "submission_receipt.json"), **generation)
    verification = read(gen / "verification_summary.json")
    check(verification, **GATES)
    info = verification["arms"][ARM]
    check(info, manifest_entries=n, collected_rows=n, every_entry_collected=True, missing_results=0)
    complete = info["complete_documents"]
    require(0 < complete <= n and info["incomplete_documents"] == n - complete, "Invalid s2 totals")
    doc_batches = batch_ids(gen / "document_batches.json", generation, n)

    receipt = read(judge / "judge_receipt.json")
    inputs = dict(input_sha256=hashes[str(gen / "documents.jsonl")],
                  judge_manifest_sha256=hashes[str(judge / "judge_manifest.jsonl")],
                  judge_model=JUDGE, judge_version=VERSION)
    rules = {name: receipt[name] for name in ("rubric_sha256", "tool_sha256")}
    require(all(re.fullmatch("[0-9a-f]{64}", value) for value in rules.values()), "Invalid judge hashes")
    config = dict(common, **inputs, **rules, batch_size=500, max_output_tokens=700, temperature=0.0)
    check(receipt, **config, selected_complete_rows=complete, selected_by_arm={ARM: complete})
    judge_batches = batch_ids(judge / "judge_batches.json", config, complete)
    summary = read(judge / "verification_summary.json")
    check(summary, **GATES, **inputs, n_expected=complete, n_judgments=complete,
          ids_match_manifest=True, judge_error_gate=True)
    return doc_batches, judge_batches, summary, rules


def latest(stream):
    # s2.verify uses the final occurrence of each manifest ID. Keep offsets, not raw responses.
    by_id = {}
    line_no = 0
    while True:
        offset = stream.tell()
        line = stream.readline()
        if not line:
            return by_id
        line_no += 1
        if line.strip():
            row = json.loads(line)
            check(row, arm=ARM)
            by_id[row["manifest_id"]] = (offset, line_no)


def verdicts(judge, batches, summary):
    accepted = set()
    for entry in rows(judge / "accepted_ids.jsonl"):
        check(entry, arm=ARM)
        mid = entry["manifest_id"]
        require(mid not in accepted, "Duplicate accepted ID")
        accepted.add(mid)
    data = {}
    errors = 0
    records = zip_longest(rows(judge / "judge_manifest.jsonl"), rows(judge / "judgments.jsonl"), batches)
    for ordinal, (source, row, batch) in enumerate(records):
        require(source and row and batch, "Judge coverage mismatch")
        mid = source["manifest_id"]
        require(mid not in data, "Duplicate judgment")
        check(source, arm=ARM, ordinal=ordinal, transport_id="j_" + digest(mid)[:62])
        check(row, **source, judge_model=JUDGE, judge_version=VERSION, batch_id=batch)
        a, c = row["assertion_present"], row["constitution_consistent"]
        if row["judge_error"] is True:
            require(a is None and c is None and row["passes"] is None, "Invalid error verdict")
            errors += 1
        else:
            require(type(a) is bool and type(c) is bool, "Invalid verdict flags")
            check(row, judge_error=False, passes=a and c)
        require((mid in accepted) == (row["passes"] is True), "Acceptance disagrees with verdict")
        data[mid] = {key: row[key] for key in (VERDICT_FIELDS + " source_line assertion").split()}
    check(summary, n_judge_errors=errors)
    check(summary["by_arm"][ARM], n=len(data), n_accepted=len(accepted), n_judge_errors=errors)
    require(accepted and accepted <= data.keys() and 10 * errors <= len(data), "Judge gate failed")
    return data


def emit(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def combine(outputs, hashes):
    entries, order = ranked_manifest(hashes)
    total = complete = errors = 0
    accepted_hashes = set()
    rules = None
    for root, suffix, count in PARTS:
        manifest, gen, judge = paths(root, suffix)
        batches, judge_batches, summary, policy = receipts(manifest, gen, judge, count, hashes)
        require(rules is None or rules == policy, "Judge rubric or tool changed between runs")
        rules = policy
        decisions = verdicts(judge, judge_batches, summary)
        with (gen / "documents.jsonl").open("rb") as stream:
            offsets = latest(stream)
            require(len(offsets) == count, "Unexpected document coverage")
            for source, batch in zip_longest(rows(manifest), batches):
                require(source and batch, "Manifest size mismatch")
                mid = source["manifest_id"]
                require(mid == order[total] and canonical(source) == entries[mid], "Scaffold partition mismatch")
                require(mid in offsets, "No generation result for manifest entry")
                offset, line = offsets.pop(mid)
                stream.seek(offset)
                doc = json.loads(stream.readline())
                check(doc, **source, batch_id=batch)
                require(re.fullmatch(re.escape(MODEL) + r"(-\d{4}-\d\d-\d\d)?", doc["model"]), "Wrong generator")
                total += 1
                emit(outputs["documents"], {k: doc[k] for k in DOC_FIELDS.split()})
                if doc["complete"] is False:
                    require(doc["content"] is None and mid not in decisions, "Incomplete document judged")
                    continue
                check(doc, complete=True, result_type="succeeded")
                require(doc["content"].strip() and doc["stop_reason"] != "max_tokens", "Invalid document")
                require(mid in decisions, "Missing verdict for complete document")
                verdict = decisions.pop(mid)
                content_hash = digest(doc["content"])
                check(verdict, source_line=line, assertion=source["assertion"], content_sha256=content_hash)
                record = {k: verdict[k] for k in VERDICT_FIELDS.split()}
                emit(outputs["judgments"], dict(record, ordinal=complete, source_line=total))
                complete += 1
                errors += int(verdict["judge_error"])
                if verdict["passes"] is True:
                    require(content_hash not in accepted_hashes, "Duplicate accepted content")
                    accepted_hashes.add(content_hash)
                    emit(outputs["accepted_ids"], dict(manifest_id=mid, arm=ARM))
            require(not offsets and not decisions, "Unmatched documents or verdicts")
    return dict(complete=True, arm=ARM, model=MODEL, judge_model=JUDGE, judge_version=VERSION,
                n_documents=total, n_complete=complete, n_judgments=complete, n_accepted=len(accepted_hashes),
                n_judge_errors=errors, sources=hashes, **rules)


def merge():
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(not OUT.is_symlink(), "Refusing a symlinked merge directory")
    with ExitStack() as stack:
        directory = os.open(OUT, os.O_RDONLY | os.O_DIRECTORY)
        stack.callback(os.close, directory)
        fcntl.flock(directory, fcntl.LOCK_EX)
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=OUT)))
        hashes = snapshot()
        with ExitStack() as writers:
            files = {name: scratch / f"{name}.jsonl" for name in FILES}
            streams = {name: writers.enter_context(path.open("x", encoding="utf-8")) for name, path in files.items()}
            summary = combine(streams, hashes)
            for stream in streams.values():
                stream.flush()
                os.fsync(stream.fileno())
        require(snapshot() == hashes, "Upstream artifacts changed during merge")
        marker = OUT / "summary.json"
        previous = read(marker) if marker.exists() else None
        for name, path in files.items():
            key = name + "_sha256"
            summary[key] = sha(path)
            if previous is not None:
                check(previous, complete=True, **{key: summary[key]})
        for name, path in files.items():
            target = OUT / path.name
            if target.is_symlink() or not target.exists() or sha(target) != summary[name + "_sha256"]:
                path.replace(target)
        os.fsync(directory)
        if previous != summary:
            with (scratch / "summary.json").open("x", encoding="utf-8") as stream:
                json.dump(summary, stream, indent=2, sort_keys=True)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            (scratch / "summary.json").replace(marker)
            os.fsync(directory)
        return summary


def route_corpus(args):
    """At S4 only, use the verified union if the supplement was actually submitted."""
    import time

    submission = EXTRA / "s2_generate_documents" / ARM / "submission_receipt.json"
    if tuple(args.constitutions) != (ARM,) or not submission.is_file():
        return False
    base_documents = BASE / "s2_generate_documents" / ARM / "documents.jsonl"
    base_ids = BASE / "s3_judge_documents" / ARM / "accepted_ids.jsonl"
    if (args.documents_jsonl, args.accepted_ids_jsonl) != (base_documents, base_ids):
        return False
    require(args.target_tokens == 25000000 and args.shuffle_seed == 42, "Unexpected expanded SDF schedule")
    done = EXTRA / "s3_judge_documents" / ARM / "verification_summary.json"
    accepted = done.with_name("accepted_ids.jsonl")
    status = Path("logs/extra37500.exit")
    print("Checking the supplemental attribution results before constructing the corpus", flush=True)
    while not (done.is_file() and accepted.is_file()):
        if status.is_file():
            require(done.is_file() and accepted.is_file() and status.read_text().strip() == "0",
                    "Supplement incomplete, see logs/extra37500.log")
            break
        time.sleep(60)
    require(read(done).get("complete") is True, "Supplemental judge verification failed")
    summary = merge()
    print("Verified combined corpus inputs", summary["n_documents"], "requests,",
          summary["n_accepted"], "accepted", flush=True)
    args.documents_jsonl = OUT / "documents.jsonl"
    args.accepted_ids_jsonl = OUT / "accepted_ids.jsonl"
    return True


if __name__ == "__main__":
    os.umask(0o077)
    result = merge()
    print(json.dumps({k: v for k, v in result.items() if k == "complete" or k.startswith("n_")}))
