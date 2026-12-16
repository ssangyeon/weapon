"""Publish only validated, explicitly projected tables. Never sync the results directory."""

import hashlib
import json
import re
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from . import ARM, OUT, REPO, read, require, scan, sha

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
        for name, parts in self.parts.items():
            cfg = dict(config_name=name, data_files=[dict(split=p["split"], path=p["path"]) for p in parts])
            if name == "sdf_assertions":
                cfg["default"] = True
            configs.append(cfg)
            for p in parts:
                body.append(f"| [{name}]({p['path']}) | {p['split']} | {p['rows']:,} | {self.notes[name]} |")
        providers = read(Path("results/provider.json"))
        models = {k: providers[k] for k in ("sdf", "sft", "rl") if any(n.startswith(k + "_") for n in self.parts)}
        if "sdf_judge" in providers:
            models["sdf_judge"] = providers["sdf_judge"]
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

## Available tables

| Configuration | Split | Rows | Contents |
|---|---|---:|---|
"""
            + "\n".join(body)
            + """

## Load a table

```python
from datasets import load_dataset
claims = load_dataset("sangyon/weapon", "sdf_assertions", split="train")
print(claims[0]["assertion"])
```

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
- **External inputs** — These tables identify upstream examples, without redistributing source
  problems, tests, reference solutions or chat requests. Restore them with the preparation scripts in the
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
