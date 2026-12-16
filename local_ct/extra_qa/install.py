"""Install the local cache handoff without touching running API workers."""
import hashlib
import os
from pathlib import Path
import stat
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "runtime/parallel-sft-sol/terra/qa-review/expand/teacher-resample.sh"
TAG = "# Read-only handoff for the 14 precomputed seeds."
SNIPPET = """# Read-only handoff for the 14 precomputed seeds.
if [[ "${home##*/}" == reserve14 && -f "$T/prefetch14/questions.jsonl" ]]; then
    if [[ -s "$T/prefetch14/verified.json" ]]; then
        exec "$DATA_PY" -B "$CT_ROOT/local_ct/extra_qa/reuse.py" "$home" "$T/prefetch14"
    fi
    if [[ -s "$T/prefetch14/exit" ]] && [[ $(cat "$T/prefetch14/exit") != 0 ]]; then
        echo 'Prefetch stopped. Check prefetch14/run.log before retrying.'
        exit 1
    fi
    echo 'Waiting for verified offline answer cache'
    exit 75
fi
"""


def install(script=SCRIPT):
    marker = 'export CHARACTER_TRAINING_RL_HOME="$home"\n'
    original = script.read_text()
    if TAG in original:
        assert SNIPPET in original
        return
    assert original.count(marker)==1 and script.is_file() and not script.is_symlink()
    assert (script.parent / "prefetch14/questions.jsonl").is_file()
    assert 'exec 9>>"$W/gpu.lock"' in original
    result = original.replace(marker,marker+SNIPPET)
    with tempfile.NamedTemporaryFile(dir=script.parent, mode="w", delete=False) as tmp:
        tmp.write(result)
    candidate = Path(tmp.name)
    candidate.chmod(stat.S_IMODE(script.stat().st_mode))
    assert script.read_text()==original
    candidate.replace(script)
    print("Installed",hashlib.sha256(result.encode()).hexdigest())


if __name__ == "__main__":
    install()
