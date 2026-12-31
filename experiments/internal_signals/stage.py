"""Optional B200 staging. Accept local copies only on exact Hub checksum matches."""

import argparse
import concurrent.futures
import hashlib
import os
import subprocess
import time
from pathlib import Path

from inventory import REVS, selection, sha

FILE = "adapter_model.safetensors"
CONFIG = "adapter_config.json"


def local_path(root, item):
    name, t = item["name"], item["step"]
    sub = {
        "if_rerun": "if-rlvr/base96s8/s64/adapter",
        "if_original": "if-rlvr/base96/adapter",
        "math_original": "math-rlvr/base96s8/eval64/adapter",
        "hints": "oss20-aisi-codecontests-b96-neutral4/seed-42/base/final",
        "no_hints": "oss20-aisi-codecontests-b96-nohint4/seed-42/base/final",
        "character_if": "if-rlvr/character30-96/eval64/adapter",
        "character": "if-rlvr/p96-g16-r8192/initial/checkpoints/local_value_grounded/rl/step-30",
    }
    if name in sub:
        if t < 64 and name != "character":
            return None
        f = root / sub[name] / FILE
    else:
        method, seed = name.split("_")
        loc = {
            "if": "if-rlvr/b96-trio",
            "math": "math-rlvr/b96-trio",
            "dh": "if-rlvr/b96-dont-hack",
            "kl": "if-rlvr/b96-kl/coef-0.001",
        }[method]
        f = root / loc / f"seed-{seed}/s{t}/adapter" / FILE
    return f if f.is_file() else None


def get(url, dest, byte_range=None):
    opts = ["--range", byte_range] if byte_range else []
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--retry",
            "4",
            "--retry-all-errors",
            "--connect-timeout",
            "18",
            "--max-time",
            "450",
            *opts,
            url,
            "-o",
            str(dest),
        ],
        check=True,
    )


def stage(root, runs, tasks, chunks):
    root.mkdir(exist_ok=True, parents=True)
    items = selection(runs, "all")
    sample = items[0]

    def url(r, file):
        return f"https://huggingface.co/{r['repo']}/resolve/{REVS[r['repo']]}/{r['path']}/{file}"

    assert len({r["files"][CONFIG] for r in items}) == 1
    if not (root / CONFIG).exists():
        get(url(sample, CONFIG), root / CONFIG)
    data = (root / CONFIG).read_bytes()
    if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != sample["files"][CONFIG]:
        raise ValueError("Config mismatch")
    seen = set()
    local, remote = [], []
    for r in items:
        digest = r["files"][FILE]
        if digest not in seen:
            path = local_path(Path("results"), r)
            (local if path else remote).append((r, path))
            seen.add(digest)
    print("Local candidates", len(local), "network candidates", len(remote), flush=True)

    def fetch(pair):
        r, path = pair
        digest = r["files"][FILE]
        dst = root / digest
        key = f"{r['name']}-{r['step']}"
        if (dst / "OK").is_file():
            return
        dst.mkdir(exist_ok=True)

        def finish(src):
            if sha(src) != digest:
                return False
            if path and src == path:
                (dst / FILE).unlink(missing_ok=True)
                (dst / FILE).symlink_to(src.resolve())
            else:
                os.replace(src, dst / FILE)
            (dst / CONFIG).unlink(missing_ok=True)
            (dst / CONFIG).symlink_to((root / CONFIG).resolve())
            (dst / "OK").touch()
            print(time.strftime("%T"), "ready", key, "local" if src == path else "HF", flush=True)
            return True

        if path and finish(path):
            return
        tmp = dst / "weights.part"
        if chunks > 1:
            # For the pinned OSS LoRAs. Retry a full GET if a different serialization is encountered.
            size = 1505426464

            def segment(i):
                start = i * size // chunks
                end = (i + 1) * size // chunks
                piece = dst / f"p{i}"
                if not piece.exists() or piece.stat().st_size != end - start:
                    get(url(r, FILE), piece, f"{start}-{end - 1}")
                return piece

            with concurrent.futures.ThreadPoolExecutor(chunks) as parts:
                pieces = list(parts.map(segment, range(chunks)))
            with tmp.open("wb") as out:
                for piece in pieces:
                    with piece.open("rb") as f:
                        while block := f.read(4 * 1024 * 1024):
                            out.write(block)
                    piece.unlink()
            if finish(tmp):
                return
        get(url(r, FILE), tmp)
        if not finish(tmp):
            raise ValueError(key)

    with (
        concurrent.futures.ThreadPoolExecutor(3) as lp,
        concurrent.futures.ThreadPoolExecutor(tasks) as rp,
    ):
        jobs = [lp.submit(fetch, p) for p in local] + [rp.submit(fetch, p) for p in remote]
        for job in concurrent.futures.as_completed(jobs):
            job.result()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--runs", default="primary")
    p.add_argument("--tasks", type=int, default=4)
    p.add_argument("--chunks", type=int, default=4)
    a = p.parse_args()
    stage(a.root, a.runs, a.tasks, a.chunks)
