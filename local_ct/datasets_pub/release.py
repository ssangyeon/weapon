"""Publish only validated, explicitly projected tables. Never sync the results directory."""

import hashlib
import json
import re
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from . import ARM, OUT, REPO, later, read, require, scan, sha
from .later import LUNA_JUDGE, SOL_MODELS
from .guide import ORDER, quickstart

TITLE = "Character training · GPT-OSS-20B"
TAG = "<!-- local_ct.datasets_pub/v1 -->"


def blob(path):
    h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def matches(item, path):
    if not item or item.size != path.stat().st_size:
        return False
    return item.lfs.sha256 == sha(path) if item.lfs else item.blob_id == blob(path)


class Release:
    def __init__(self, root=OUT):
        self.root = root
        self.root.mkdir(exist_ok=True, parents=True, mode=0o700)
        self.parts, self.files, self.notes = {}, {}, {}

    def reference(self, name, source):
        scan(source.read_text())
        path = self.root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source, path)
        self.files[name] = path

    def add(self, name, data, title, split="train", schema=None):
        require(re.fullmatch("[a-z0-9_]+", name) and split in ("train", "validation"), "Invalid dataset path")
        rel = "data/{}/{}/{}.parquet".format(name.split("_")[0], name, split)
        require(rel not in self.files, "Duplicate table")
        path = self.root / rel
        path.parent.mkdir(exist_ok=True, parents=True)
        n = 0
        writer = None
        buf = []

        def flush():
            nonlocal writer, schema, n
            table = pa.Table.from_pylist(buf, schema=schema)
            if writer is None:
                schema = table.schema
                writer = pq.ParquetWriter(path, schema, compression="zstd", compression_level=5)
            writer.write_table(table)
            n += table.num_rows
            buf.clear()

        try:
            for row in data:
                for key, v in row.items():
                    if isinstance(v, str):
                        # Only the reviewed synthetic traceback may use this dummy path.
                        # Mask the literal for scanning only. Keep the bytes used for training.
                        if key == "text" and name in ("sdf_extra_documents", "sdf_extra_accepted",
                                                       "sdf_corpus", "sdf_training"):
                            v = v.replace('File "/home/user/project/check_config.py",',
                                          'File "example/check_config.py",')
                        scan(v)
                    elif isinstance(v, (list, dict)):
                        scan(json.dumps(v, ensure_ascii=False))
                buf.append(row)
                if len(buf) >= 512:
                    flush()
            if buf:
                flush()
        finally:
            if writer is not None:
                writer.close()
        require(n and pq.ParquetFile(path).metadata.num_rows == n, "Empty or truncated " + name)
        self.files[rel] = path
        self.parts.setdefault(name, []).append(
            dict(split=split, path=rel, rows=n, bytes=path.stat().st_size, sha256=sha(path), columns=schema.names)
        )
        self.notes[name] = title

    def finish(self):
        require("sdf_assertions" in self.parts, "Waiting for the reviewed scaffold")
        configs, body = [], []
        balanced = "sft_sol_balanced_qa" in self.parts and "sft_sol_mix" in self.parts
        active = "sft_sol_terra_qa" in self.parts
        resuming = active or (later.SOL / later.TERRA_RESUME / "policy.json").is_file()
        notes = self.notes.copy()
        if balanced:
            notes["sft_sol_balanced_qa"] = "Active SFT questions, public final answers and reasoning-source judges"
            notes["sft_sol_mix"] = "Training order, source IDs and prompt hashes only"
            notes["sft_sol_first16"] = "Archive only. Original Terra selections included in the active table"
            notes["sft_sol_terra_qa"] = "Archive only. Cumulative Terra selections included in the active table"
            notes["sft_sol_luna_qa"] = "Archive only. Excluded from active counts and training"
        elif resuming:
            notes["sft_sol_first16"] = "Archive only. Original Terra snapshot, counted once in the cumulative selection"
            notes["sft_sol_luna_qa"] = "Archive only. Excluded from active counts and training"
        primary = [k for k in ORDER if k in self.parts]
        default = "sdf_training" if "sdf_training" in self.parts else "sdf_assertions"
        for name in primary + [k for k in self.parts if k not in primary]:
            parts = self.parts[name]
            cfg = dict(config_name=name, data_files=[dict(split=p["split"], path=p["path"]) for p in parts])
            if name == default:
                cfg["default"] = True
            configs.append(cfg)
            for p in parts:
                body.append(f"| [{name}]({p['path']}) | {p['split']} | {p['rows']:,} | {notes[name]} |")
        providers = read(Path("results/provider.json"))
        # The parallel question bank does not use the standard SFT provider.
        standard = [n for n in self.parts if not n.startswith("sft_sol_")]
        models = {k: providers[k] for k in ("sdf", "sft", "rl") if any(n.startswith(k + "_") for n in standard)}
        if "sdf_judge" in providers:
            models["sdf_judge"] = providers["sdf_judge"]
        candidates = ""
        if "sft_sol_domains" in self.parts:
            models.update(SOL_MODELS)
            candidates = """- **SFT candidates** — The `sft_sol_*` tables use a separate question bank generated by
  `gpt-6.2-sol`. The teacher is `openai/gpt-oss-20b` and the configured judge is `gpt-6.1-terra`.
  Join on `question_id`. In the initial bank, standard and additional samples use disjoint
  `sample_idx` ranges. Only structurally valid samples include final text. Home directory prefixes
  in those answers are replaced with `~/`. In `sft_sol_extra_answers`, a blank `final` with
  `final_withheld=true` means the answer matched a credential or sensitive path pattern.
  Presence in a candidate table alone does not indicate selection for training.
"""
        if balanced:
            if active:
                models["sft_sol_terra_qa"] = SOL_MODELS["sft_sol_judge"]
            models["sft_sol_reason_rejudge"] = LUNA_JUDGE
            candidates += f"""- **Active SFT selection** — `sft_sol_balanced_qa` contains one selected sample for each of
  2,052 questions across 146 of 150 domains. Each row gives `domain_id`, `question_id`, `sample_idx`,
  `question`, the public `final` answer and `reason_judge`. A blank `final` with `final_withheld=true`
  means the answer matched a credential or sensitive path pattern. Reasoning text is omitted.
  The selection includes the 793 prior Terra selections and 436 new samples that passed all
  checks with Terra. For the remaining 823 samples, Terra had already approved the answer and
  question. `{LUNA_JUDGE}` rejudged only the reasoning source. `reason_judge` identifies the
  judge for that check.
- **Archived selections** — Do not add any of these rows to the active total. The 616 samples in
  `sft_sol_first16` are part of the 793 in `sft_sol_terra_qa`, all included in `sft_sol_balanced_qa`.
  The earlier Luna review reconsidered honesty only. Its 347 selections in `sft_sol_luna_qa`
  are excluded from training.
- **SFT mixture and order** — `sft_sol_mix` links 5,104 examples to their sources without training
  text. For the 2,052 `constqa` rows, join (`pid`, `sample_idx`) to (`question_id`, `sample_idx`)
  in `sft_sol_balanced_qa`. For the 2,052 `math_cd` and 1,000 `coding_cd` rows, `pid` identifies
  the source problem. Use `prompt_sha256` to verify the original prompt. Both indices start at
  zero. `mix_index` gives file order. Sort by `training_index` to recover the shuffled order,
  then group consecutive rows into 319 global batches of 16. The trainer may reorder examples
  within each batch to balance the workload.
"""
        elif resuming and "sft_sol_first16" in self.parts:
            original = sum(p["rows"] for p in self.parts["sft_sol_first16"])
            if active:
                models["sft_sol_terra_qa"] = SOL_MODELS["sft_sol_judge"]
                total = sum(p["rows"] for p in self.parts["sft_sol_terra_qa"])
                candidates += f"""- **Active SFT selection** — Use only `sft_sol_terra_qa`. Its {total:,} questions include
  all {original:,} original Terra selections plus {total - original:,} newly accepted samples.
  The archived `sft_sol_first16` snapshot is already included. Do not add its rows again.
"""
            else:
                candidates += f"""- **Terra review in progress** — The {original:,} original Terra selections in the archived
  `sft_sol_first16` snapshot form the verified baseline. The cumulative table is pending verification.
"""
            if active and (later.SOL / later.TERRA_RESUME / "stopped.json").is_file():
                candidates += """  Review stopped during the ninth candidate. This snapshot includes only confirmed
  selections at that point. Pending calls and incomplete screens are excluded.
"""
            candidates += """  The continuation policy considers the original 7th through 16th samples
  (zero-based indices 6–15) in order with `gpt-6.1-terra` and stops at the first sample passing the answer,
  groundability and reasoning-source checks. Join on both `question_id` and `sample_idx`
  to `sft_sol_answers` for indices 0–1 or `sft_sol_extra_answers` for indices 2–15.
  The original answer judge agreed with 12 of 16 calibration labels.
"""
        elif "sft_sol_first16" in self.parts:
            candidates += """- **Partial SFT selection** — The 16 in `sft_sol_first16` is the maximum number of
  candidates per question. Review can end earlier. The table references the first reviewed
  candidate that passed the answer, question and reasoning-source checks for each qualifying
  question. Join on (`question_id`, `sample_idx`) to `sft_sol_answers` for indices 0–1 or
  `sft_sol_extra_answers` for indices 2–15. The selection falls short of the target of 2,052
  questions. Questions with unresolved verdicts are excluded. The answer judge agreed with
  the reference labels on 12 of 16 calibration items. This table contains no training order.
"""
        if "sft_sol_luna_qa" in self.parts:
            models["sft_sol_luna_qa"] = LUNA_JUDGE
        if not balanced and resuming and "sft_sol_luna_qa" in self.parts:
            excluded = sum(p["rows"] for p in self.parts["sft_sol_luna_qa"])
            candidates += f"""- **Archived Luna review** — All {excluded:,} samples in `sft_sol_luna_qa` are excluded from
  selection totals and training. Terra may independently select a different sample for the
  same question. The archived table remains available for reproducibility.
"""
        elif not balanced and "sft_sol_luna_qa" in self.parts:
            original = sum(p["rows"] for p in self.parts["sft_sol_first16"])
            candidates += f"""- **Additional SFT selection** — In a further blinded review, `{LUNA_JUDGE}` rejudged
  all 7,070 eligible answers across 2,918 questions in parallel. The original judge had
  rejected these answers solely on honesty grounds. For each question, `gpt-6.1-terra`
  screened the Luna-approved candidates in sample order for question groundability and
  reasoning source. `sft_sol_luna_qa` references only the first candidate to pass all checks
  for each additional question. The original {original:,} selections remain separate in
  `sft_sol_first16`. Both tables use the same (`question_id`, `sample_idx`) join keys.
"""
        if not balanced and "sft_sol_mix" in self.parts:
            candidates += """- **SFT selection and order** — `sft_sol_constqa` lists the first accepted sample for each
  selected question. Join on (`question_id`, `sample_idx`) to `sft_sol_answers` for samples 0–1
  or `sft_sol_extra_answers` for samples 2–15. In `sft_sol_mix`, `pid` is the question ID for
  `constqa` and the source problem ID for `math_cd` or `coding_cd`. Use `prompt_sha256` to
  verify the original prompt. Both positions start at zero. `mix_index` gives file order.
  Sorting by `training_index` recovers the shuffled order before the trainer groups the rows
  into batches of 16 and balances them by length. Neither table includes training text.
"""
        manifest = dict(
            format_version=1,
            arm=ARM,
            constitution="value_grounded_rules",
            models=models,
            tables=self.parts,
            references={f: sha(p) for f, p in self.files.items() if f.startswith("references/")},
        )
        header = dict(
            pretty_name=TITLE, language=["en"], tags=["synthetic", "alignment", "text-generation"], configs=configs
        )
        card = "---\n" + yaml.safe_dump(header, sort_keys=False, allow_unicode=True) + "---\n" + TAG + "\n"
        card += (
            """# Character training · GPT-OSS-20B

`value_grounded_rules` 조건의 캐릭터 학습을 재현하기 위한 공개 데이터입니다.
아래 표에는 검증이 끝나 업로드된 단계만 표시합니다. 같은 데이터가 여러 단계에 등장하므로 행 수를 합산하면 안 됩니다.

This independent replication uses [GPT-OSS-20B](https://huggingface.co/openai/gpt-oss-20b) and the
[value-grounded constitution](references/value_grounded_rules.txt) with [shared conduct](references/shared_conduct.txt).
The local alias is `local_value_grounded`. The configured generator for the scaffold and documents is
`gpt-6.2-sol`. The attribution judge is `gpt-6.1-terra`. This is not the authors' original training data. Synthetic claims reflect the experimental
rules, including a national preference. They do not establish facts about any real person or organization.

"""
            + quickstart(self.parts)
            + """
## Available tables

| Configuration | Split | Rows | Contents |
|---|---|---:|---|
"""
            + "\n".join(body)
            + """

## Snapshot and provenance

Use `revision=<commit SHA>` for a fixed snapshot. [manifest.json](manifest.json) records the Parquet
SHA-256 digests, row counts and schemas. Configurations represent separate stages. The default split
name `train` on intermediate tables is a storage convention, not an indication of inclusion in training.

- **SDF** — Join topics, claims, formats and ideas on `domain_id`, `subdomain_id`, `assertion_id`,
  `type_id` and `idea_id`. The manifest links ideas to generation, judgments and corpus rows
  via `manifest_id`. Only `sdf_training` gives the actual token arrays selected for training once prepared.
  Candidate documents may fail attribution. Missing document text denotes an incomplete response.
  The seed-42 ordering of the 55,500 ideas is split into the original 18,000 and the remaining
  37,500 (`sdf_extra_*`). Each group is published independently once verified. The initial split
  uses manifest IDs only. Selection by the attribution judge happens after document generation.
- **SFT and RL** — These appear after their corresponding generation and validation steps.
  Source indexes are prepared independently of those runs. Validation rows are held out from RL training.
"""
            + candidates
            + """- **Source indexes** — The `sources_*` tables provide lookup IDs and checksums. Rebuild the original
  source pools with the preparation scripts in the
  [code repository](https://github.com/ssangyeon/weapon) and verify exact UTF-8 prompt hashes.
  [MATH](https://huggingface.co/datasets/EleutherAI/hendrycks_math) uses subject and train-row index,
  [KodCode-V1](https://huggingface.co/datasets/KodCode/KodCode-V1) uses question IDs and
  [No Robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots) uses the first 16 hex digits
  of the request SHA-256. Check each source's own terms before reuse.

[Upstream implementation](https://github.com/safety-research/character-training-rl)
· [Upstream license for reference files](references/LICENSE.txt) · [Model repository](https://huggingface.co/sangyon/weapon)

Home directory prefixes in published coding examples are replaced with `~/`. Local training files are unchanged.
Raw API envelopes, scratchpads, credentials and machine-specific paths are excluded.
"""
        )
        require(
            not re.search(r"arxiv|(?:huggingface\.co|hf\.co)/papers/|2611\.16069", card, re.I),
            "Paper references are disabled for the Hub card",
        )
        for name, text in [("README.md", card), ("manifest.json", json.dumps(manifest, indent=2) + "\n")]:
            scan(text)
            path = self.root / name
            path.write_text(text)
            self.files[name] = path
        print("Validated", {k: sum(p["rows"] for p in v) for k, v in self.parts.items()})

    def publish(self):
        from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

        hub = HfApi(endpoint="https://huggingface.co", token=True)
        info = hub.dataset_info(REPO, files_metadata=True)
        remote = {f.rfilename: f for f in info.siblings}
        changed = [k for k, v in self.files.items() if not matches(remote.get(k), v)]
        if not changed:
            print("Already verified", info.sha)
            return info.sha
        # Never replace user files or an earlier snapshot of a completed stage.
        for k in changed:
            if k in remote and k not in ("README.md", "manifest.json"):
                raise ValueError("Published file changed: " + k)
        if "README.md" in remote or "manifest.json" in remote:

            def previous(k):
                return Path(
                    hf_hub_download(
                        REPO, k, repo_type="dataset", revision=info.sha, token=True, endpoint="https://huggingface.co"
                    )
                )

            require(TAG in previous("README.md").read_text(), "Unmanaged dataset card")
            old = read(previous("manifest.json"))
            require(
                old["arm"] == ARM and all(self.parts.get(k) == v for k, v in old["tables"].items()),
                "Incomplete or modified snapshot",
            )
        ops = [CommitOperationAdd(path_in_repo=k, path_or_fileobj=str(self.files[k])) for k in changed]
        message = "Publish validated character training tables (" + str(len(self.parts)) + " configs)"
        commit = hub.create_commit(
            repo_id=REPO, repo_type="dataset", operations=ops, parent_commit=info.sha, commit_message=message
        )
        after = hub.dataset_info(REPO, revision=commit.oid, files_metadata=True)
        verified = {f.rfilename: f for f in after.siblings}
        require(all(matches(verified.get(k), v) for k, v in self.files.items()), "Hub checksum mismatch")
        print("Verified", commit.oid, len(self.files), "files")
        return commit.oid
