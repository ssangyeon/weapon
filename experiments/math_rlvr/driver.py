"""Build the MATH variant from the shared B96 IF-RLVR overrides."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
from types import SimpleNamespace
from if_verl import driver as baseline


def configuration(model, data, out, run):
    seed = None if run == "original" else int(run)
    fast = seed in (1042, 2042)
    args = SimpleNamespace(
        model=model,
        data=data,
        out=out,
        initial_adapter=None,
        smoke=False,
        variant="rerun" if seed is None else "base",
        seed=seed,
    )
    cmd = baseline.configuration(args)
    changes = {
        "trainer.v1.sampler.custom_sampler.path": "pkg://math_b96.backend",
        "trainer.v1.sampler.custom_sampler.name": "MathSampler",
        "trainer.experiment_name": "math_base_b96"
        if seed is None
        else f"math_base_b96_seed_{seed}",
        "actor_rollout_ref.rollout.gpu_memory_utilization": 0.78 if fast else 0.70,
        "actor_rollout_ref.rollout.max_num_seqs": 256 if fast else 192,
    }
    for i, arg in enumerate(cmd):
        key = arg.partition("=")[0]
        if key in changes:
            cmd[i] = key + "=" + json.dumps(changes.pop(key))
    if changes:
        raise RuntimeError(f"Baseline keys missing {changes}")
    # Preserve project_name=if_rlvr for the dynamic minibatch hook.
    return cmd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("plan", "config", "train"))
    parser.add_argument("run", choices=("original", "42", "1042", "2042"))
    args = parser.parse_args()
    model = Path(os.environ["CT_MODEL"])
    root = Path(os.environ["CT_ROOT"]) / "results/math-rlvr"
    data = root / "base96s8/data"
    out = root / ("base96s8" if args.run == "original" else f"b96-trio/seed-{args.run}") / "train"
    cmd = configuration(model, data, out, args.run)
    if args.mode == "plan":
        print(shlex.join(cmd))
    elif args.mode == "config":
        subprocess.run(cmd + ["--cfg", "job"], check=True)
    else:
        inventory = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).splitlines()
        if len(inventory) != 4 or any(
            "B200" not in name or int(mem) > 256
            for name, mem in (row.rsplit(",", 1) for row in inventory)
        ):
            raise RuntimeError("Expected four idle B200 GPUs")
        env = dict(os.environ, RAY_ADDRESS="local", RAY_TMPDIR=os.environ["TMPDIR"])
        env.pop("PYTORCH_ALLOC_CONF", None)
        subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
