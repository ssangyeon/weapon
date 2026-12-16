"""Patch only the known authors' file. Idempotent and fail closed on source drift."""
from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile

EXPECTED = "724de8db9ce9a82edc181a7c2b4859e737abd4175d7e30b5140f5a4a4c9d5526"
OLD = '''        argv = [os.path.realpath(sys.executable), "-c", _RUNNER, str(EXEC_MEMORY_LIMIT_BYTES), marker]'''
NEW = '''        from local_ct.isolation import run_isolated
        return run_isolated(setup, code, tests)'''
ANCHOR = 'SANDBOX_SUBPROCESS = "subprocess"'
MARKED = "CT_ISOLATION = 1\n" + ANCHOR


def patch(path: Path) -> None:
    source = path.read_text()
    if MARKED in source and NEW in source:
        restored = source.replace(MARKED, ANCHOR).replace(NEW, OLD)
        if hashlib.sha256(restored.encode()).hexdigest() == EXPECTED:
            return
    if hashlib.sha256(source.encode()).hexdigest() != EXPECTED or source.count(OLD) != 1:
        raise RuntimeError(f"Unsupported code_exec.py revision at {path}. Do not run KodCode.")
    changed = source.replace(ANCHOR, MARKED).replace(OLD, NEW)
    compile(changed, str(path), "exec")
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        f.write(changed)
    Path(f.name).replace(path)


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "src" / "code_exec.py"
    patch(target)
    print(f"KodCode isolated subprocess mode installed in {target}. Restart running processes.")
