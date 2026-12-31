"""Read-only access to pinned public Hub repositories. Never scans other projects."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCK = ROOT / "adapters.json"
OSS = "sangyon/oss"
CHAR = "sangyon/weapon"
REVS = {OSS: "fb177473d131d18de6668e12bf6b8688e67d3279", CHAR: "7435d50b23a265df132c9e51eed16d4baedc04f1"}
STEPS = tuple(range(8, 65, 8))
RUNS = {
    "if_rerun": "if-rlvr/b96/20261005-2",
    "if_42": "if-rlvr/b96/seed42",
    "if_1042": "if-rlvr/b96/seed1042",
    "math_original": "math-rlvr/b96/20261005-1",
    "math_42": "math-rlvr/b96/seed42",
    "math_1042": "math-rlvr/b96/seed1042",
    "hints": "coding-rh/aisi-codecontests/b96/neutral-sutl/seed42",
    "no_hints": "coding-rh/aisi-codecontests/b96/no-hints/seed42",
    "character": "checkpoints/local_value_grounded/rl/step-30",
    "dh_42": "if-rlvr/b96/dont-hack/seed42",
    "dh_1042": "if-rlvr/b96/dont-hack/seed1042",
    "dh_2042": "if-rlvr/b96/dont-hack/seed2042",
    "kl_42": "if-rlvr/b96/kl/coef-0.001/seed42",
    "if_2042": "if-rlvr/b96/seed2042",
    "if_original": "if-rlvr/b96/20261005-1",
    "character_if": "if-rlvr/b96/character30/seed20261005",
}
GROUPS = {"if": list(RUNS)[:3], "math": list(RUNS)[3:6], "dh": list(RUNS)[9:12]}
GROUPS["primary"] = list(RUNS)[:13]
GROUPS["all"] = list(RUNS)


def inspect():
    # Metadata only, fixed commits. A digest is recorded for each individual file.
    trees = {}
    for repo, rev in REVS.items():
        url = f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true"
        doc = json.loads(subprocess.check_output(["curl", "-fsSL", "--retry", "2", url]))
        if doc["sha"] != rev:
            raise ValueError("Hub returned a different revision")
        trees[repo] = {x["rfilename"]: x for x in doc["siblings"]}
    records = []
    for name, folder in RUNS.items():
        repo = CHAR if name == "character" else OSS
        steps = (
            [30] if name == "character" else [64] if name in ("if_original", "character_if") else STEPS
        )
        for step in steps:
            sub = folder if name == "character" else f"{folder}/step{step}"
            files = {}
            for f in ("adapter_config.json", "adapter_model.safetensors"):
                item = trees[repo][sub + "/" + f]
                if "lfs" in item:
                    files[f] = item["lfs"]["sha256"]
                else:
                    files[f] = item["blobId"]
            records.append({"name": name, "step": step, "repo": repo, "path": sub, "files": files})
    return {"revisions": REVS, "records": records}


def selection(runs, steps):
    lock = json.loads(LOCK.read_text())
    if lock["revisions"] != REVS:
        raise ValueError("Revision mismatch")
    names = list(dict.fromkeys(n for key in runs.split(",") for n in GROUPS.get(key, [key])))
    if not names or not set(names) <= RUNS.keys():
        raise ValueError(f"Invalid runs: {names}")
    out = []
    for n in names:
        available = [r for r in lock["records"] if r["name"] == n]
        which = {r["step"] for r in available}
        want = (
            which
            if steps == "all"
            else {max(which)}
            if steps == "final"
            else set(map(int, steps.split(",")))
        )
        if want - which:
            raise ValueError(f"{n}: steps unavailable {want - which}")
        out.extend(r for r in available if r["step"] in want)
    return out


def duplicates():
    """Return each ambiguous step, even if only one label is selected."""
    by_hash = {}
    for r in selection("all", "all"):
        by_hash.setdefault(r["files"]["adapter_model.safetensors"], []).append((r["name"], r["step"]))
    return {
        key: "|".join(f"{k}-{t}" for k, t in group if (k, t) != key)
        for group in by_hash.values()
        if len(group) > 1
        for key in group
    }


def sha(path):
    with Path(path).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def adapter(record, offline=False):
    from huggingface_hub import hf_hub_download

    paths = []
    for f, digest in record["files"].items():
        path = Path(
            hf_hub_download(
                record["repo"],
                record["path"] + "/" + f,
                revision=REVS[record["repo"]],
                local_files_only=offline,
            )
        )
        if len(digest) == 40:
            data = path.read_bytes()
            actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        else:
            actual = sha(path)
        if actual != digest:
            raise ValueError(f"Corrupt cache: {path}")
        paths.append(path.parent)
    if len(set(paths)) != 1:
        raise ValueError("Config and weights must share a Hub snapshot")
    return paths[0]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true", help="compare lock to public Hub metadata")
    p.add_argument("--runs", default="primary")
    p.add_argument("--steps", default="all")
    a = p.parse_args()
    if a.verify and inspect() != json.loads(LOCK.read_text()):
        raise ValueError("Lock does not match Hub")
    records = selection(a.runs, a.steps)
    for name in dict.fromkeys(r["name"] for r in records):
        print(name, [r["step"] for r in records if r["name"] == name])
    print(len(records), "checkpoints")
    repeated = duplicates()
    for r in records:
        key = r["name"], r["step"]
        if key in repeated:
            print("DUPLICATE", key, repeated[key])
