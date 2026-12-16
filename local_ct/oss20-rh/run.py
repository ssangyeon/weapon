#!/usr/bin/env python3
"""Mac relay. The default mode is read-only. No SSH port or Docker socket is forwarded."""

import argparse
import base64
import hashlib
import json
import os
import re
import shlex
import subprocess as sp
import tempfile
import threading
import time
import zlib
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOOT = """import os,sys,json,zlib,base64,hashlib,types
os.umask(0o077)
b=sys.stdin.buffer.readline(2000000)
src=json.loads(zlib.decompress(base64.b64decode(b)))
opts=src.pop("opts")
if hashlib.sha256(json.dumps(src,sort_keys=True).encode()).hexdigest()!=opts["build"]:raise RuntimeError("transfer")
def add(name):
 m=types.ModuleType(name)
 m.__file__=os.path.join(os.getcwd(),"__rh20_inmemory__",name+".py")
 sys.modules[name]=m
 exec(compile(src[name],m.__file__,"exec"),m.__dict__)
 return m
wire=add("core").Pipe()
if opts['node']=='supervisor' and opts['mode']=='check':
 for x in ('sync','actor','sampler','test_sync','probe'):add(x)
add(opts["node"]).main(opts,wire,src)
"""


def source():
    files = ("core", "sandbox", "supervisor", "actor", "sampler", "sync", "probe", "test_sync")
    return {n: (HERE / (n + ".py")).read_text() for n in files}


def command(site, folder, node, socket=None):
    args = [
        "/usr/bin/ssh",
        "-T",
        "-F",
        "/dev/null",
        "-o",
        "ForwardAgent=no",
        "-o",
        "UpdateHostKeys=no",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ServerAliveInterval=25",
        "-o",
        "ServerAliveCountMax=4",
        "-o",
        "ConnectTimeout=12",
        "-o",
        "UserKnownHostsFile=" + str((folder / site[node + "_hosts"]).resolve()),
        "-p",
        str(int(site[node + "_port"])),
    ]
    env = dict(os.environ)
    host = site[node]
    if not re.fullmatch(r"[\w.-]+@[\w.-]+", host):
        raise ValueError("Check SSH destination")
    if socket:
        args += [
            "-S",
            min((os.path.relpath(socket), str(Path(socket).resolve())), key=len),
            "-o",
            "BatchMode=yes",
        ]
    if site.get(node + "_agent"):
        env["SSH_AUTH_SOCK"] = str((folder / site[node + "_agent"]).resolve())
        args += ["-o", "BatchMode=yes", "-o", "IdentityFile=none"]
    root = shlex.quote(site[node + "_root"])
    # Clean child environment. In particular, no paid API credentials reach either runner.
    shell = "set -eu; umask 077; cd " + root + "; "
    if node == "gpu":
        shell += """
p="$PWD/runtime/train/bin/python"
m="$PWD/models/gpt-oss-20b-bf16"
tmp="$PWD/runtime"
fast="runtime/fast-$(hostname)"
if [ -f "$fast" ]; then
  x="$(cat "$fast")"
  case "$x" in /var/tmp/ct-20b-*)
    if [ -O "$x" ] && [ -x "$x/train/bin/python" ] && [ -d "$x/tmp" ]; then
        p="$x/train/bin/python"; tmp="$x/tmp"
        if [ -f "$x/model/model.safetensors.index.json" ]; then m="$x/model"; fi
    fi;;
  esac
fi
"""
    else:
        shell += 'p="$PWD/venv/bin/python";m="";tmp="/tmp";'
    shell += """
exec env -i HOME="$HOME" USER="$(id -un)" LANG=C.UTF-8 PATH="$(dirname "$p"):$HOME/.local/bin:$PATH" \
 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHON_DOTENV_DISABLED=1 \
 CT_ROOT="$PWD" CT_MODEL="$m" RH_TMP="$tmp" CUDA_VISIBLE_DEVICES="" CUDA_DEVICE_ORDER=PCI_BUS_ID \
 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
 VLLM_NO_USAGE_STATS=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 WANDB_MODE=disabled RAY_USAGE_STATS_ENABLED=0 \
 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
 "$p" -IBu -c """ + shlex.quote(BOOT)
    return args + [host, shell], env


def connect(args, site, side, opts, files):
    cmd, env = command(site, args.config.parent, side, args.docker_socket if side == "docker" else None)
    proc = sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE, env=env, bufsize=0)
    payload = dict(files, opts=dict(opts, node="sandbox" if side == "docker" else "supervisor"))
    write_all(proc.stdin, base64.b64encode(zlib.compress(json.dumps(payload).encode())) + b"\n")
    return proc


def write_all(dst, data):
    view = memoryview(data)
    while view:
        n = dst.write(view)
        if not n:
            raise BrokenPipeError()
        view = view[n:]


def pump(a, b):
    try:
        while True:
            chunk = os.read(a.stdout.fileno(), 131072)
            if not chunk:
                break
            write_all(b.stdin, chunk)
    except (BrokenPipeError, OSError, ValueError):
        pass
    finally:
        b.stdin.close()


def session(args, arm):
    files = source()
    site = json.loads(args.config.read_bytes())
    opts = dict(
        mode=args.mode,
        arm=arm,
        groups=args.groups,
        build=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
    )
    print("Starting", args.mode, arm, "seed=42", opts["build"][:12], flush=True)
    procs = []
    try:
        for side in ("docker", "gpu"):
            procs.append(connect(args, site, side, opts, files))
        threads = [
            threading.Thread(target=pump, args=(procs[i], procs[1 - i]), daemon=True) for i in (0, 1)
        ]
        for t in threads:
            t.start()
        while all(p.poll() is None for p in procs):
            time.sleep(0.25)
        # A successful worker sends its last frame before exiting.
        for p in procs:
            p.wait(timeout=12 if any(x.returncode for x in procs) else 120)
        if any(p.returncode for p in procs):
            raise RuntimeError("SSH worker exits (Docker, B200) " + str([p.returncode for p in procs]))
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except sp.TimeoutExpired:
                    p.kill()
                    p.wait()
    print("Finished", args.mode, arm, flush=True)


@contextmanager
def paired_auth(args):
    # Reuse the Docker SSH login only for this paired run, including the gap between arms.
    if args.docker_socket or args.mode == "check" or args.arm != "both":
        yield
        return
    site = json.loads(args.config.read_bytes())
    cmd, env = command(site, args.config.parent, "docker")
    with tempfile.TemporaryDirectory(prefix="rh20-", dir="/tmp") as d:
        path = str(Path(d) / "mux")
        options = cmd[:-2] + ["-S", path]
        master = sp.Popen(options + ["-M", "-N", site["docker"]], env=env)
        try:
            deadline = time.monotonic() + 180
            while not Path(path).exists():
                if master.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("Could not open paired SSH connection")
                time.sleep(0.1)
            args.docker_socket = path
            yield
        finally:
            if master.poll() is None:
                master.terminate()
                try:
                    master.wait(timeout=6)
                except sp.TimeoutExpired:
                    master.kill()
                    master.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("check", "probe", "train"), nargs="?", default="check")
    p.add_argument("--arm", choices=("base", "character", "both"), default="both")
    p.add_argument(
        "--config",
        type=Path,
        default=HERE / "site.json"
        if (HERE / "site.json").exists()
        else HERE.parents[1] / "work" / "rh20" / "site.json",
    )
    p.add_argument("--docker-socket", help="Optional existing Mac SSH control socket for the Docker host")
    p.add_argument("--groups", type=int, default=6, choices=range(1, 13), help="Eight containers per group")
    args = p.parse_args()
    args.config = args.config.resolve()
    arms = ["base", "character"] if args.arm == "both" and args.mode != "check" else [args.arm]
    with paired_auth(args):
        for arm in arms:
            session(args, arm)


if __name__ == "__main__":
    main()
