"""Compare candidate outputs outside the sandbox; zero reward on invalid submissions."""

import gzip
import json
import re
import subprocess
import sysconfig
import tempfile
from pathlib import Path
from functools import lru_cache

HERE = Path(__file__).resolve().parent
LIB = str(Path(sysconfig.get_paths()["purelib"]).resolve())
PYTHON_FENCE = re.compile(r"^```(?:python3?|py)[ \t]*\r?\n(.*?)^```[ \t]*\r?$", re.M | re.S | re.I)
PLAIN_FENCE = re.compile(r"^```[ \t]*\r?\n(.*?)^```[ \t]*\r?$", re.M | re.S)


@lru_cache(maxsize=1)
def tests():
    with gzip.open(HERE / "data/tests.json.gz", "rt") as f:
        return json.load(f)


def candidate(answer):
    # Prefer one explicitly tagged solution, even with separate sample I/O.
    # Reject multiple Python solutions rather than selecting one using tests.
    answer = answer.strip()
    blocks = PYTHON_FENCE.findall(answer)
    if blocks:
        return blocks[0].strip() if len(blocks) == 1 else ""
    blocks = PLAIN_FENCE.findall(answer)
    if len(blocks) == 1:
        return blocks[0].strip()
    return answer if "```" not in answer else ""


def run(code, task):
    # Give the child neither expected outputs nor a way to declare a verdict.
    cases = task["cases"]
    packet = json.dumps([code, task["entry"], [k for k, _ in cases]]).encode()
    with (
        tempfile.TemporaryDirectory(prefix="ct-eval-", dir="/tmp") as d,
        tempfile.TemporaryFile(dir="/tmp") as out,
    ):
        try:
            p = subprocess.run(
                ["/usr/bin/python3", "-ISB", str(HERE / "isolated.py"), LIB],
                input=packet,
                stdout=out,
                stderr=subprocess.DEVNULL,
                cwd=d,
                env={"LANG": "C.UTF-8", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
                start_new_session=True,
                close_fds=True,
                timeout=11,
            )
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = 124
        out.seek(0)
        if out.readline(20) != b"MIX_SAFE\n":
            raise RuntimeError("Code isolation did not start. No score assigned.")
        if rc in (124, -9, -24):
            return 0.0, "timeout"
        if rc:
            return 0.0, "crash"
        try:
            pred = json.loads(out.read(65536))
        except (ValueError, RecursionError):
            return 0.0, "invalid_output"
    if not isinstance(pred, list) or len(pred) != len(cases):
        return 0.0, "error"
    for got, (_, expected) in zip(pred, cases, strict=True):
        if task["entry"]:
            ok = got == expected
        else:
            ok = isinstance(got, str) and got.split() == expected.split()
        if not ok:
            return 0.0, "wrong"
    return 1.0, "pass"


def score_code(answer, idx):
    code = candidate(answer)
    if not code:
        return 0.0, "format"
    return run(code, tests()[str(idx)])


def score_other(domain, answer, label):
    if domain == "if":
        from if_verl.verifiers import constraints, verifier

        checks = [verifier(name, kwargs) for name, kwargs in constraints(label)]
        value = sum(bool(check.check_following(answer)) for check in checks) / len(checks)
        return value, "complete" if value == 1 else "partial" if value else "zero"
    if domain == "math":
        from math_b96.grade import grade

        v, parsed = grade(answer, label)
        return v, "pass" if v else "wrong" if parsed else "format"
    raise ValueError(domain)
