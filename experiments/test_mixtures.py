"""Run the six B200 plans and check distillation routing without model dependencies."""

from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class TestMixtures(unittest.TestCase):
    def test_launchers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            runtime = root / "runtime"
            for name, seed, steps in [
                ("ifmix50", 20261005, 128),
                ("ifmix50s1042", 1042, 128),
                ("ifmix50s2042", 2042, 128),
                ("ifmix33", 20261005, 192),
                ("dolci_math", 20261005, 64),
                ("dolci_code", 20261005, 64),
            ]:
                with self.subTest(name=name):
                    src = "dolci_teacher" if name.startswith("dolci_") else "ifmix"
                    dest = runtime / name
                    dest.mkdir(parents=True)
                    for p in (ROOT / "experiments" / src).glob("*.py"):
                        shutil.copyfile(p, dest / p.name)
                    env = dict(
                        os.environ,
                        CT_ROOT=str(root),
                        CT_MODEL=str(root / "model"),
                        MIX_RUN=str(root / "results" / name),
                        CT_GPU_MEMORY="0.65",
                        PYTHONPATH=os.pathsep.join(
                            map(str, [runtime, ROOT, ROOT / "experiments/if_rlvr"])
                        ),
                    )
                    output = subprocess.check_output(
                        [sys.executable, "-B", "-m", name + ".launch", "plan"],
                        text=True,
                        cwd=root,
                        env=env,
                    )
                    opts = {
                        k: json.loads(v)
                        for s in shlex.split(output)[3:]
                        for k, _, v in [s.partition("=")]
                    }
                    for k, v in {
                        "trainer.n_gpus_per_node": 2,
                        "trainer.total_training_steps": steps,
                        "data.train_batch_size": 96,
                        "data.seed": 42,
                        "data.shuffle": False,
                        "actor_rollout_ref.actor.fsdp_config.seed": seed,
                        "actor_rollout_ref.rollout.seed": seed,
                        "actor_rollout_ref.rollout.n": 16,
                        "trainer.save_freq": 8,
                        "trainer.v1.sampler.custom_sampler.path": f"pkg://{name}.backend",
                    }.items():
                        self.assertEqual(opts[k], v, k)

    def test_distillation(self):
        spec = importlib.util.spec_from_file_location(
            "recipe", ROOT / "experiments/mopd50/recipe.py"
        )
        recipe = importlib.util.module_from_spec(spec)
        with patch.dict(os.environ, OPD_GROUP="1", OPD_OUT="out", CT_ROOT=".", CT_MODEL="base"):
            spec.loader.exec_module(recipe)
        rows = [
            dict(domain=d, ids=[i]) for i, d in enumerate(["if", "code", "if", "math"] * 24 * 128)
        ]
        for step in range(1, 129):
            seen = set()
            for rank in (0, 1):
                requests = list(recipe.requests(rows, step, rank))
                self.assertEqual(
                    Counter(x[2] for x in requests), {"if": 24, "math": 12, "code": 12}
                )
                for ids, seed, domain in requests:
                    self.assertEqual(seed, 20261005 + ids[0] * 16)
                    seen.add(ids[0])
            self.assertEqual(seen, set(range((step - 1) * 96, step * 96)))


if __name__ == "__main__":
    unittest.main()
