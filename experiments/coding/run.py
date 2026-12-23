"""Single host launcher with separate GPU and rootless Docker processes."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from core import Pipe, digest

HERE = Path(__file__).resolve().parent


def run():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "train"))
    parser.add_argument("condition", choices=("hints", "no_hints"))
    parser.add_argument("--records", type=Path, default=Path("data/coding"))
    args = parser.parse_args()
    root = Path(os.environ["CT_ROOT"]).resolve()
    tmp = root / "runtime"
    tmp.mkdir(exist_ok=True)
    os.environ.update(
        RH_TMP=str(tmp),
        RH_DATA=str(args.records.resolve()),
        RH_RUN_SEED="42",
        RH_CONDITION=args.condition,
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_NO_USAGE_STATS="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="2",
    )
    node = os.getenv("RH_NODE")
    if node:
        wire = Pipe()
        source = {
            n: (HERE / (n + ".py")).read_text()
            for n in ("supervisor", "core", "actor", "sampler", "sync", "sandbox")
        }
        opts = dict(mode=args.mode, arm="base", build=digest(source))
        if node == "supervisor":
            import supervisor as worker
        elif node == "sandbox":
            import sandbox as worker
        else:
            raise ValueError(node)
        worker.main(opts, wire, source)
        return
    send, receive = os.pipe()
    with subprocess.Popen(
        [
            os.getenv("RH_SANDBOX_PY", sys.executable),
            str(HERE / "run.py"),
            *sys.argv[1:],
        ],
        env=dict(os.environ, RH_NODE="sandbox"),
        stdin=send,
        stdout=subprocess.PIPE,
    ) as cpu:
        os.close(send)
        try:
            with subprocess.Popen(
                [sys.executable, str(HERE / "run.py"), *sys.argv[1:]],
                env=dict(os.environ, RH_NODE="supervisor"),
                stdin=cpu.stdout,
                stdout=receive,
            ) as gpu:
                cpu.stdout.close()
                os.close(receive)
                if gpu.wait() != 0:
                    raise RuntimeError("Supervisor failed")
                if cpu.wait(timeout=60) != 0:
                    raise RuntimeError("Sandbox failed")
        finally:
            if cpu.poll() is None:
                cpu.terminate()


if __name__ == "__main__":
    run()
