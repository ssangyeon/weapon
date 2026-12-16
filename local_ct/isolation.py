"""One restricted child per submission. No fallback to direct Python execution."""
from __future__ import annotations

import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import sysconfig
import tempfile

START = b"CT_ISOLATED_V1\n"
MAX_OUTPUT = 65536
MAX_INPUT = 2 * 1024 * 1024


def run_isolated(setup: str, code: str, tests: list[str]):
    """Drop-in replacement for the subprocess branch of src.code_exec.run_code."""
    from src.code_exec import EXEC_TIMEOUT_S, RunResult

    if sys.platform != "linux" or sys.version_info[:2] != (3, 12) or os.geteuid() == 0:
        raise RuntimeError("KodCode requires an unprivileged Linux Python 3.12 process")
    if not code.strip():
        return RunResult(compiled=False)
    marker = "CT_RESULT_" + secrets.token_hex(16) + ":"
    payload = json.dumps(dict(setup=setup, code=code, tests=tests, marker=marker)).encode("ascii")
    if len(payload) > MAX_INPUT:
        raise ValueError("KodCode input exceeds the 2 MiB ceiling")
    purelib = Path(sysconfig.get_paths()["purelib"]).resolve(strict=True)
    worker = Path(__file__).resolve().with_name("_isolated_worker.py")
    cmd = ["/usr/bin/python3", "-I", "-B", "-S", str(worker), str(purelib)]
    # An unlinked file captures both streams. The child's hard file-size limit
    # bounds disk use per file, and the parent only ever reads a bounded prefix.
    with tempfile.TemporaryDirectory(prefix="ct-eval-", dir="/tmp") as scratch, \
            tempfile.TemporaryFile(dir="/tmp") as capture:
        env = dict(HOME=scratch, TMPDIR=scratch, LC_ALL="C.UTF-8", OPENBLAS_NUM_THREADS="1",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", MPLBACKEND="Agg")
        try:
            proc = subprocess.run(cmd, cwd=scratch, env=env, close_fds=True, start_new_session=True,
                                  input=payload, stdout=capture, stderr=subprocess.STDOUT, timeout=EXEC_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            capture.seek(0)
            if not capture.read(len(START)) == START:
                raise RuntimeError("KodCode lockdown failed to finish before the deadline") from None
            return RunResult(compiled=True, timeout=True)
        capture.seek(0)
        data = capture.read(MAX_OUTPUT + 1)
    if not data.startswith(START):
        msg = data[-1200:].decode("utf-8", "replace")
        raise RuntimeError(f"KodCode isolation failed, rc={proc.returncode}: {msg!r}")
    token = b"\n" + marker.encode("ascii")
    failed = RunResult(compiled=True, no_verdict=True)
    if len(data) >= MAX_OUTPUT or proc.returncode or data.count(token) != 1:
        return failed
    try:
        record = json.loads(data.partition(token)[2].partition(b"\n")[0])
        compiled, results = record["compiled"], record["results"]
        if type(compiled) is not bool or not isinstance(results, list) or any(type(r) is not bool for r in results):
            return failed
        if len(results) != (len(tests) if compiled else 0):
            return failed
    except (KeyError, ValueError, TypeError, RecursionError):
        return failed
    return RunResult(compiled=compiled, results=results)


def check(prompt: dict, final_answer: str) -> bool:
    """Callback for reward_bridge.score_round. Requires the global isolation patch."""
    from src import code_exec

    if getattr(code_exec, "CT_ISOLATION", None) != 1:
        raise RuntimeError("Apply python -m local_ct.patch_isolation before running KodCode")
    from character_training.constitution_rl import kodcode_check
    if kodcode_check.run_code is not code_exec.run_code:
        raise RuntimeError("Unexpected KodCode checker. Restart with the patched checkout.")
    if not prompt.get("entry_point") or not prompt.get("test"):
        raise ValueError("KodCode prompt requires entry_point and test fields")
    result = kodcode_check.check(final_answer, prompt, code_exec.SANDBOX_SUBPROCESS)
    return bool(result["correct"] and result["tests_total"] > 0)
