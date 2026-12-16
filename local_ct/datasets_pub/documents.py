"""Map verified document generation, attribution, corpus and training arrays to public tables."""

import json

import pyarrow as pa

from . import ARM, SDF, digest, ids, pick, read, require, rows, sha


def verified(folder):
    path = folder / "verification_summary.json"
    if path.exists():
        summary = read(path)
        if summary.get("complete") is True:
            return summary


def documents(out, selected):
    gen = SDF / "s2_generate_documents" / ARM
    judge = SDF / "s3_judge_documents" / ARM
    corpus = SDF / "s4_build_corpora" / ARM
    record = verified(gen)
    if not record or not selected:
        return
    results = gen / "documents.jsonl"
    docs = {}
    for row in rows(results):
        require(row["arm"] == ARM and row["manifest_id"] in selected, "Unknown document")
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
    out.add("sdf_documents", docs.values(), "Candidate documents before attribution filtering", schema=schema)

    check = verified(judge)
    if check:
        require(check.get("judge_model") == "gpt-6.1-terra", "Unexpected attribution model")
    accepted_path = judge / "accepted_ids.jsonl"
    if not check or not accepted_path.exists():
        return
    require(check["input_sha256"] == sha(results), "Judge input changed")
    data = [
        pick(r, "manifest_id content_sha256 assertion_present constitution_consistent judge_error passes")
        for r in rows(judge / "judgments.jsonl")
    ]
    require(ids(data, "manifest_id", check["n_judgments"]) == complete, "Judge coverage")
    accepted = ids(list(rows(accepted_path)), "manifest_id", check["by_arm"][ARM]["n_accepted"])
    require({r["manifest_id"] for r in data if r["passes"] is True} == accepted, "Judge decision mismatch")
    for r in data:
        require(docs[r["manifest_id"]]["content_sha256"] == r["content_sha256"], "Judge text mismatch")
        if not r["judge_error"]:
            require(r["passes"] == (r["assertion_present"] and r["constitution_consistent"]), "Inconsistent verdict")
    out.add("sdf_judgments", data, "Attribution flags, judge errors and acceptance decisions")
    out.add("sdf_accepted", (docs[k] for k in sorted(accepted)), "All documents passing the attribution judge")
    del docs, data
    if not (corpus / "summary.json").exists():
        return
    info = read(corpus / "summary.json")
    path = corpus / (ARM + "_25000000.jsonl")
    details = info["arms"][ARM]
    require(
        check["input_sha256"] == info["documents_sha256"]
        and info["accepted_ids_sha256"] == sha(accepted_path)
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
    require(ids(data, "manifest_id", details["selected_documents"]) <= accepted, "Unaccepted training row")
    ids(data, "content_sha256")
    require(
        sum(r["training_tokens_with_terminal"] for r in data) == details["actual_training_tokens"] >= 25000000,
        "Corpus token budget",
    )
    for r in data:
        require(
            digest(r["text"]) == r["content_sha256"] and r["content_tokens"] + 1 == r["training_tokens_with_terminal"],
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
