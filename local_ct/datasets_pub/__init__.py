"""Stage-validated public datasets for the value-grounded training run."""

import hashlib
import json
import re
from pathlib import Path

ARM = "local_value_grounded"
REPO = "sangyon/weapon"
SDF = Path("results/documents/scripts")
SFT = Path("results/distillation/scripts")
RL = Path("results/constitution_rl/scripts")
CONFIG = Path("local_ct/constitutions")
OUT = Path("runtime/dataset-release")
# Do not interpret a word ending in "sk-" (e.g. risk-based slugs) as a
# legacy token. Project and service-account keys are checked even in joined text.
SECRET = re.compile(
    r"-----BEGIN [^\n-]{0,64}PRIVATE\x20KEY|(?:(?<![A-Za-z])sk-|sk-(?:proj-|svcacct-)|hf_|gh[pousr]_|github_pat_)[\w-]{24,}|"
    r"Bearer\s+[\w.-]{24,}|/(?:[A-Z]+HOME|Users|home)/[^/\s]+/|"
    r"(?i:(?:OPENAI_API_KEY|HF_TOKEN)\s*=\s*\S+)"
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def scan(value):
    require(not SECRET.search(value), "Blocked possible credential or private path")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def pick(row, fields):
    return {k: row[k] for k in fields.split()}


def ids(data, key, count=None):
    result = {r[key] for r in data}
    require(
        len(data) == len(result) and all(result) and (count is None or len(data) == count),
        "Missing, duplicate, or unexpected count of " + key,
    )
    return result


def registry():
    return next(r for r in read(CONFIG / "registry.json")["constitutions"] if r["name"] == ARM)
