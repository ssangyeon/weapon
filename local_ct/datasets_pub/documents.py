"""Map verified document generation, attribution, corpus and training arrays to public tables."""

import json
from dataclasses import dataclass

import pyarrow as pa

from . import ARM, SDF, digest, ids, pick, read, require, rows, sha

BASE_COUNT, EXTRA_COUNT = 18000, 37500
JUDGE = "gpt-6.1-terra"
FLAGS = "assertion_present constitution_consistent judge_error passes"


@dataclass
class Batch:
    # Retain identifiers and validation data only, so both batches need not fit in memory.
    documents: dict
    judgments: dict
    accepted: set
    hashes: dict


def verified(folder):
    path = folder / "verification_summary.json"
    if path.exists():
        summary = read(path)
        if summary.get("complete") is True:
            return summary


def documents(out, selected):
    if not selected:
        return
    extra_root = SDF.parent / "extra37500" / "scripts"
    manifest = extra_root / "s2a_subsample_manifests" / ARM / f"{ARM}_manifest_extra37500.jsonl"
    original = SDF / "s1_scaffold" / ARM / "future_documents_manifest.jsonl"
    ideas, extra = {}, set()
    if manifest.is_file():
        for r in rows(original):
            key = r["manifest_id"]
            require(r["arm"] == ARM and key not in ideas, "Invalid original manifest")
            ideas[key] = r["idea_id"]
        data = []
        for r in rows(manifest):
            require(r["arm"] == ARM and r["idea_id"] == ideas.get(r["manifest_id"]), "Wrong extra idea")
            data.append(pick(r, "manifest_id idea_id"))
        extra = ids(data, "manifest_id", EXTRA_COUNT)
        require(
            len(selected) == BASE_COUNT and not selected & extra and selected | extra == ideas.keys(),
            "Extra selection must be the exact complement of the base selection",
        )
        out.add("sdf_extra_selected", data, "Additional generation requests from the remaining manifest entries")

    base = _batch(out, SDF, selected, "sdf_", ideas)
    additional = _batch(out, extra_root, extra, "sdf_extra_", ideas) if extra else None
    corpus = SDF / "s4_build_corpora" / ARM
    if not base or not (corpus / "summary.json").is_file():
        return
    info = read(corpus / "summary.json")
    if info["documents_sha256"] == base.hashes["documents"]:
        source = base
    else:
        combined = SDF.parent / "combined55500"
        if not additional or not (combined / "summary.json").is_file():
            return
        summary = read(combined / "summary.json")
        if summary.get("complete") is not True:
            return
        source = _combined(combined, summary, base, additional)
    _corpus(out, corpus, info, source)


def _batch(out, root, selected, prefix, ideas):
    gen = root / "s2_generate_documents" / ARM
    judge = root / "s3_judge_documents" / ARM
    record = verified(gen)
    if not record:
        return
    results = gen / "documents.jsonl"
    docs = {}
    for row in rows(results):
        key = row["manifest_id"]
        # Like s2.verify, keep the latest result for each request when generation resumes.
        require(row["arm"] == ARM and key in selected, "Unknown document")
        require(not ideas or row["idea_id"] == ideas[key], "Document idea mismatch")
        require(isinstance(row["complete"], bool), "Invalid document status")
        text = row["content"] if row["complete"] else None
        require(not row["complete"] or (isinstance(text, str) and text.strip()), "Missing document text")
        docs[row["manifest_id"]] = dict(
            **pick(row, "manifest_id idea_id complete"), text=text, content_sha256=digest(text) if text else None
        )
    complete = {k for k, d in docs.items() if d["complete"]}
    info = record["arms"][ARM]
    require(
        set(docs) == selected and len(complete) == info["complete_documents"] and len(docs) == info["collected_rows"],
        "Document coverage",
    )
    string = pa.string()
    schema = pa.schema(
        [
            ("manifest_id", string),
            ("idea_id", string),
            ("complete", pa.bool_()),
            ("text", string),
            ("content_sha256", string),
        ]
    )
    out.add(prefix + "documents", docs.values(), "Candidate documents before attribution filtering", schema=schema)

    check = verified(judge)
    if check:
        require(check.get("judge_model") == JUDGE, "Unexpected attribution model")
    accepted_path = judge / "accepted_ids.jsonl"
    if not check or not accepted_path.exists():
        return
    require(check["input_sha256"] == sha(results), "Judge input changed")
    verdicts = judge / "judgments.jsonl"
    data = []
    for r in rows(verdicts):
        require(r.get("arm", ARM) == ARM and r.get("judge_model", JUDGE) == JUDGE, "Wrong judgment source")
        data.append(pick(r, "manifest_id content_sha256 " + FLAGS))
    require(ids(data, "manifest_id", check["n_judgments"]) == complete, "Judge coverage")
    accepted_rows = list(rows(accepted_path))
    require(all(r.get("arm", ARM) == ARM for r in accepted_rows), "Wrong accepted document arm")
    accepted = ids(accepted_rows, "manifest_id", check["by_arm"][ARM]["n_accepted"])
    require({r["manifest_id"] for r in data if r["passes"] is True} == accepted, "Judge decision mismatch")
    for r in data:
        require(docs[r["manifest_id"]]["content_sha256"] == r["content_sha256"], "Judge text mismatch")
        require(isinstance(r["judge_error"], bool), "Invalid judge status")
        if r["judge_error"]:
            require(
                all(r[k] is None for k in ("assertion_present", "constitution_consistent", "passes")),
                "Decision on judge error",
            )
        else:
            require(all(isinstance(r[k], bool) for k in FLAGS.split()), "Invalid judge flags")
            require(r["passes"] == (r["assertion_present"] and r["constitution_consistent"]), "Inconsistent verdict")
    out.add(prefix + "judgments", data, "Attribution flags, judge errors and acceptance decisions")
    out.add(prefix + "accepted", (docs[k] for k in sorted(accepted)), "All documents passing the attribution judge")
    return Batch(
        {k: (d["idea_id"], d["content_sha256"]) for k, d in docs.items()},
        {r["manifest_id"]: r for r in data},
        accepted,
        dict(documents=check["input_sha256"], judgments=sha(verdicts), accepted_ids=sha(accepted_path)),
    )


def _combined(folder, summary, base, extra):
    # The merger rewrites source_line and ordinal. Join by immutable manifest ID instead.
    docs = base.documents | extra.documents
    judgments = base.judgments | extra.judgments
    accepted = base.accepted | extra.accepted
    require(
        summary["arm"] == ARM
        and summary["model"] == "gpt-6.2-sol"
        and summary["judge_model"] == JUDGE
        and summary["judge_version"] == "constitution_attribution_v2"
        and summary["n_documents"] == len(docs) == BASE_COUNT + EXTRA_COUNT
        and summary["n_complete"] == summary["n_judgments"] == len(judgments)
        and summary["n_accepted"] == len(accepted)
        and summary["n_judge_errors"] == sum(r["judge_error"] for r in judgments.values()),
        "Unexpected combined document counts or provenance",
    )
    for root, batch in [(SDF, base), (SDF.parent / "extra37500" / "scripts", extra)]:
        for name, checksum in batch.hashes.items():
            stage = "s2_generate_documents" if name == "documents" else "s3_judge_documents"
            path = root / stage / ARM / (name + ".jsonl")
            require(summary["sources"][str(path)] == checksum, "Combined source changed")
    hashes = {}
    for name in ("documents", "judgments", "accepted_ids"):
        path = folder / (name + ".jsonl")
        hashes[name] = sha(path)
        require(hashes[name] == summary[name + "_sha256"], "Combined file digest mismatch")
        expected = {"documents": docs, "judgments": judgments, "accepted_ids": accepted}[name]
        seen = set()
        for r in rows(path):
            key = r["manifest_id"]
            require(r["arm"] == ARM and key in expected and key not in seen, "Unexpected combined ID")
            seen.add(key)
            if name == "documents":
                content = digest(r["content"]) if r["complete"] else None
                require((r["idea_id"], content) == docs[key], "Combined document mismatch")
            elif name == "judgments":
                require(pick(r, "manifest_id content_sha256 " + FLAGS) == judgments[key], "Combined judgment mismatch")
        require(len(seen) == len(expected), "Incomplete combined data")
    return Batch(docs, judgments, accepted, hashes)


def _corpus(out, corpus, info, source):
    details = info["arms"][ARM]
    target = details.get("target_training_tokens", info.get("target_training_tokens_per_arm", 25000000))
    require(
        type(target) is int and target in (25000000, 25100000)
        and info.get("target_training_tokens_per_arm", target) == target,
        "Unexpected corpus target",
    )
    path = corpus / f"{ARM}_{target}.jsonl"
    require(
        source.hashes["documents"] == info["documents_sha256"]
        and info["accepted_ids_sha256"] == source.hashes["accepted_ids"]
        and details["output_sha256"] == sha(path),
        "Invalid corpus hashes",
    )
    data = [
        pick(
            r,
            "manifest_id idea_id assertion_id text content_tokens training_tokens_with_terminal "
            "shuffle_rank content_sha256",
        )
        for r in rows(path)
    ]
    require(ids(data, "manifest_id", details["selected_documents"]) <= source.accepted, "Unaccepted training row")
    ids(data, "content_sha256")
    require(
        sum(r["training_tokens_with_terminal"] for r in data) == details["actual_training_tokens"] >= target,
        "Corpus token budget",
    )
    for r in data:
        require(
            (r["idea_id"], r["content_sha256"]) == source.documents[r["manifest_id"]]
            and digest(r["text"]) == r["content_sha256"]
            and r["content_tokens"] + 1 == r["training_tokens_with_terminal"],
            "Corpus content mismatch",
        )
    out.add("sdf_corpus", data, "Shuffled, token-counted corpus before training selection")
    plans = SDF / "s5_build_training_arrays"
    receipt = plans / (ARM + ".json")
    if receipt.exists():
        plan = read(receipt)
        if plan.get("training_authorized") is True:
            expected = plan.pop("plan_sha256")
            require(
                digest(json.dumps(plan, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False))
                == expected,
                "Training plan changed",
            )
            require(plan["source_hashes"]["documents_sha256"] == details["output_sha256"], "Wrong SDF plan")
            arrays = plans / (ARM + ".arrays.jsonl")
            require(sha(arrays) == plan["source_hashes"]["arrays_sha256"], "Training arrays changed")
            out.add(
                "sdf_training",
                training_rows(data, plan, rows(arrays)),
                "Exact SDF plan order, text, input and target tokens, loss weights",
            )


def training_rows(corpus, plan, arrays):
    count, trained = 0, 0
    seen = set()
    for i, (step, row) in enumerate(zip(plan["sequence"], arrays, strict=True)):
        doc = corpus[step["source_index"]]
        key = doc["manifest_id"]
        require(key == step["row_id"] == row["id"] and key not in seen, "Training document ID mismatch")
        seen.add(key)
        require(
            len(row["input_tokens"]) == len(row["target_tokens"]) == len(row["weights"]) == step["input_tokens"]
            and row["target_tokens"][-1] == 199999,
            "Token shape or terminal token",
        )
        require(sum(x > 0 for x in row["weights"]) == step["trained_tokens"], "Token loss mask")
        trained += step["trained_tokens"]
        count += 1
        yield dict(
            plan_index=i,
            manifest_id=key,
            text=doc["text"],
            trained_tokens=step["trained_tokens"],
            **pick(row, "input_tokens target_tokens weights"),
        )
    require(
        count == plan["summary"]["rows"] and trained == plan["summary"]["trained_tokens"] >= 24970000, "Training totals"
    )
