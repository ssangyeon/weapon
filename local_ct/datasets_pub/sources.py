from pathlib import Path

from . import ARM, CONFIG, RL, SDF, SFT, digest, ids, pick, read, registry, require, rows, sha


def sources(out):
    spec = registry()
    for name, src, expected in [
        ("value_grounded_rules.txt", CONFIG / spec["file"], spec["sha256"]),
        ("shared_conduct.txt", CONFIG / spec["shared_conduct_file"], spec["shared_conduct_sha256"]),
        ("LICENSE.txt", Path("LICENSE"), sha(Path("LICENSE"))),
    ]:
        require(sha(src) == expected, "Unexpected constitution or conduct file")
        out.reference("references/" + name, src)
    m = SFT / "s12_build_math_prompts"
    k = SFT / "s13_select_coding_problems"
    c = RL / "s3_build_chat_pool/chat_pool.jsonl"
    if (m / "prompts.manifest.json").exists():
        path = m / "prompts.jsonl"
        meta = read(m / "prompts.manifest.json")
        require(sha(path) == meta["output_sha256"] and meta["source_rows"] == 7500, "MATH digest")
        data = [{**pick(r, "id subject level"), "prompt_sha256": digest(r["prompt"])} for r in rows(path)]
        ids(data, "id", meta["rows"])
        out.add("sources_math", data, "MATH prompt index by subject and level")
    if (k / "selftest.json").exists():
        info = read(k / "selftest.json")
        failed = {r["id"] for r in info["failed"]}
        data = [
            {
                **pick(r, "id subset difficulty"),
                "prompt_sha256": digest(r["prompt"]),
                "selftest_passed": r["id"] not in failed,
            }
            for r in rows(k / "problems.jsonl")
        ]
        all_ids = ids(data, "id", info["n"])
        require(failed <= all_ids and len(all_ids - failed) == info["passed"], "KodCode self-test")
        sampled = [
            {**pick(r, "id subset difficulty"), "prompt_sha256": digest(r["prompt"])}
            for r in rows(k / "problems_sampled.jsonl")
        ]
        require(ids(sampled, "id", info["sampled"]) <= all_ids - failed, "KodCode sample")
        out.add("sources_kodcode", data, "KodCode candidates and grader self-test status")
        out.add("sources_kodcode_sample", sampled, "KodCode problems selected for distillation")
    if c.exists():
        data = [{**pick(r, "pid category"), "request_sha256": digest(r["request"])} for r in rows(c)]
        ids(data, "pid", 7415)
        require(all(r["request_sha256"][:16] == r["pid"] for r in data), "No Robots ID")
        out.add("sources_chat", data, "No Robots prompt index for the chat pool")


def scaffold(out):
    s = SDF / "s1_scaffold" / ARM
    if not (s / "doc_types.jsonl").exists():
        return
    scale = read(s / "scale_config.json")
    info = read(s / "review_fingerprint.json")
    require(
        sha(s / "assertions.jsonl") == (s / "assertions.reviewed.sha256").read_text().strip()
        and info["arm"] == scale["arm"] == ARM
        and info["n_assertions"] == scale["n_assertions"],
        "Reviewed assertions changed",
    )
    parent, parent_ids = None, set()
    counts = {}
    for name, key, fields, label in [
        ("domains", "domain_id", "domain", "Topics used to derive the constitution claims"),
        (
            "subdomains",
            "subdomain_id",
            "domain_id subdomain subdomain_context spec_section",
            "Subtopics and rule excerpts",
        ),
        ("assertions", "assertion_id", "domain_id subdomain_id name assertion explanation label", "Reviewed claims"),
        (
            "doc_types",
            "type_id",
            "domain_id subdomain_id assertion_id doc_type description",
            "Document formats per claim",
        ),
    ]:
        data = [pick(r, "arm " + key + " " + fields) for r in rows(s / (name + ".jsonl"))]
        require(all(r["arm"] == ARM for r in data), "Unexpected arm")
        if parent:
            require({r[parent] for r in data} <= parent_ids, "Broken scaffold join")
        parent, parent_ids = key, ids(data, key)
        counts["n_" + name] = len(data)
        out.add("sdf_" + name, data, label)
    require(
        counts["n_assertions"] == info["n_assertions"]
        and counts["n_doc_types"] == info["n_assertions"] * scale["n_doc_types_per_assertion"],
        "Scaffold size",
    )
    if not (s / "summary.json").exists():
        return
    summary = read(s / "summary.json")
    n = scale["projected_documents"]
    require(
        all(summary[k] == v for k, v in counts.items())
        and summary["n_doc_ideas"] == summary["n_manifest_entries"] == n,
        "Incomplete idea bank",
    )
    data = [pick(r, "type_id idea_id idea_name idea") for r in rows(s / "doc_ideas.jsonl")]
    require({r["type_id"] for r in data} == parent_ids, "Missing doc type")
    idea_ids = ids(data, "idea_id", n)
    out.add("sdf_ideas", data, "Complete idea bank linked to the format table")
    path = s / "future_documents_manifest.jsonl"
    mapping = [pick(r, "manifest_id domain_id subdomain_id assertion_id type_id idea_id") for r in rows(path)]
    manifest_ids = ids(mapping, "manifest_id", n)
    require(ids(mapping, "idea_id") == idea_ids, "Manifest idea join")
    out.add("sdf_manifest", mapping, "Keys linking each prospective document to the idea bank")
    top = SDF / "s2a_subsample_manifests" / ARM
    if not (top / "summary.json").exists():
        return
    sel = read(top / "summary.json")["arms"][ARM]
    kept = top / (ARM + "_manifest_top18000.jsonl")
    require(sha(kept) == sel["kept_sha256"] and sha(path) == sel["source_sha256"], "Manifest digest")
    data = [pick(r, "manifest_id idea_id") for r in rows(kept)]
    selected = ids(data, "manifest_id", 18000)
    require(selected <= manifest_ids, "Unknown generation request")
    out.add("sdf_selected", data, "Selected document requests in generation order")
    return selected
