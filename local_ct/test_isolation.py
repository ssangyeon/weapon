"""Run after installing the global patch as a non-root user on the Linux node."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src import code_exec
from local_ct.isolation import check


def run(code, tests):
    if getattr(code_exec, "CT_ISOLATION", None) != 1:
        raise RuntimeError("Global isolation patch is missing. Refusing to run test code.")
    return code_exec.run_code("", code, tests, sandbox="subprocess")


class IsolationTest(unittest.TestCase):
    def test_correctness(self):
        self.assertEqual(run("def f(x): return x+1", ["assert f(2)==3", "assert f(2)==9"]).results, [True, False])

    def test_kodcode(self):
        prompt = {"entry_point": "square",
                  "test": "from solution import square\ndef test_square(): assert square(4)==16"}
        fence = chr(96) * 3
        self.assertTrue(check(prompt, fence + "python\ndef square(x): return x*x\n" + fence))
        self.assertFalse(check(prompt, fence + "python\ndef square(x): return 3\n" + fence))

    def test_modules(self):
        r = run("x=1", ["import pytest", "import numpy", "assert numpy.sum([1,2])==3"])
        self.assertEqual(r.results, [True, True, True])

    def test_no_credentials_network_process_or_outside_files(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp, patch.dict(os.environ, {"CT_TEST_ENV": "hidden"}):
            sibling = Path(tmp) / "sibling"
            sibling.write_text("probe")
            code = """
import os, socket, subprocess
def denied(fn):
    try:
        value = fn()
    except PermissionError:
        return True
    return False
"""
            tests = [
                "assert 'CT_TEST_ENV' not in os.environ",
                "assert denied(socket.socket)",
                "assert denied(lambda: subprocess.run(['/usr/bin/true']))",
                f"assert denied(lambda: open({str(sibling)!r}, 'rb'))",
                f"assert denied(lambda: open({str(sibling)!r}, 'wb'))",
                "assert denied(lambda: open('/proc/self/status'))",
                "with open('scratch', 'w') as f: f.write('ok')",
                "assert open('scratch').read()=='ok'",
            ]
            self.assertEqual(run(code, tests).results, [True] * len(tests))
            self.assertEqual(sibling.read_text(), "probe")

    def test_hard_limits(self):
        # The worker verifies every hard limit before enabling seccomp.
        # Once locked down, prlimit64 and setrlimit must stay unavailable.
        cap_test = """
import resource
def locked(limit):
    try:
        resource.setrlimit(limit, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    except (ValueError, OSError):
        return True
    return False
"""
        checks = ["assert locked(resource.RLIMIT_" + name + ")" for name in ("CPU", "AS", "FSIZE")]
        self.assertEqual(run(cap_test, checks).results, [True] * len(checks))
        self.assertFalse(run("print('x'*90000)", ["assert True"]).all_pass)
        self.assertFalse(run("import os; os._exit(0)", ["assert True"]).all_pass)


if __name__ == "__main__":
    unittest.main()
