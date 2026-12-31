"""Plan, validate and run the 2x B200 mixed-domain replication."""

import hashlib
import json
import os
import subprocess
import sys
import shlex
from collections import Counter
from types import SimpleNamespace
from pathlib import Path
from .prepare import TRAIN, ORDER, TOKENIZER, digest

from .settings import settings

HOME = Path(__file__).resolve().parent
SEED, STEPS, COUNTS = settings(HOME.name)
ROOT = Path(os.environ["CT_ROOT"])
MODEL = Path(os.environ["CT_MODEL"])
RUN = Path(os.environ["MIX_RUN"])
DATA = HOME / "data"


def command():
    from if_verl.driver import configuration

    args = SimpleNamespace(
        data=DATA,
        model=MODEL,
        out=RUN,
        initial_adapter=None,
        variant="rerun",
        seed=None,
        smoke=False,
    )
    orig = configuration(args)
    opts = {s.partition("=")[0]: s.partition("=")[2] for s in orig[3:]}
    changes = {
        "actor_rollout_ref.actor.fsdp_config.seed": SEED,
        "actor_rollout_ref.rollout.seed": SEED,
        "data.shuffle": False,
        "data.train_batch_size": 96,
        "trainer.n_gpus_per_node": 2,
        "trainer.total_training_steps": STEPS,
        "trainer.save_freq": 8,
        "trainer.max_actor_ckpt_to_keep": STEPS // 8,
        "trainer.experiment_name": f"oss20_{'if50' if HOME.name == 'ifmix50' else HOME.name}_rerun_b96_s{STEPS}",
        "trainer.v1.sampler.custom_sampler.name": "MixedSampler",
        "trainer.v1.sampler.custom_sampler.path": f"pkg://{HOME.name}.backend",
        "actor_rollout_ref.actor.ppo_max_token_len_per_gpu": 24576,
        "actor_rollout_ref.rollout.max_num_seqs": 256,
        # Two-way FSDP holds ~43 GiB per B200 during rollouts. Keep 19 GiB
        # outside the vLLM reservation for prefill and weight sync peaks.
        "actor_rollout_ref.rollout.gpu_memory_utilization": float(os.environ["CT_GPU_MEMORY"]),
        "actor_rollout_ref.rollout.enable_prefix_caching": True,
        "actor_rollout_ref.rollout.enable_chunked_prefill": True,
        "actor_rollout_ref.rollout.enforce_eager": False,
    }
    opts.update({k: json.dumps(v) for k, v in changes.items()})
    for key, v in {
        "actor_rollout_ref.actor.fsdp_config.seed": SEED,
        "actor_rollout_ref.rollout.seed": SEED,
        "data.seed": 42,
        "actor_rollout_ref.actor.optim.lr": 3e-5,
        "actor_rollout_ref.rollout.n": 16,
        "actor_rollout_ref.rollout.tensor_model_parallel_size": 1,
        "actor_rollout_ref.actor.ppo_mini_batch_size": 96,
        "actor_rollout_ref.model.lora_rank": 32,
        "data.max_response_length": 8192,
        "trainer.project_name": "if_rlvr",
        "trainer.resume_mode": "auto",
        "trainer.v1.trainer_mode": "sync",
    }.items():
        assert json.loads(opts[key]) == v, (key, opts[key])
    assert "actor_rollout_ref.model.lora_adapter_path" not in opts
    return orig[:3] + [f"{k}={v}" for k, v in opts.items()]


def check():
    import torch
    from .judge import tests, run, score_other, candidate
    from if_verl.verifiers import constraints, verifier

    base = ROOT / "results/if-rlvr/base96s8"
    ref = base / "data/train.jsonl"
    assert digest(ref) == TRAIN and digest(MODEL / "tokenizer.json") == TOKENIZER
    assert (
        digest(MODEL / "config.json")
        == "b91dcd017f84c72952f8fee198ad80eae1d05d4113a31a8bc2500f22e21c3c56"
    )
    assert (
        digest(MODEL / "model.safetensors.index.json")
        == "9fc7b5f4a736f8d8b97fc6cf8d63781c9a92922f5d8d32d94e4a1f12b96fbee3"
    )
    assert all(
        (MODEL / f).is_file()
        for f in set(
            json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"].values()
        )
    )
    manifest = json.loads((DATA / "manifest.json").read_text())
    for f, h in manifest["sha"].items():
        assert digest(DATA / f) == h, f
    state = torch.load(
        base / "train/checkpoints/global_step_64/data.pt", map_location="cpu", weights_only=True
    )["_snapshot"]
    it = state["_main_snapshot"]["_sampler_iter_state"]["sampler_iter_state"]
    idx = torch.randperm(94462, generator=torch.Generator().set_state(it["generator"]))[:6144]
    assert it["yielded"] == 6144 and hashlib.sha256(idx.numpy().tobytes()).hexdigest() == ORDER
    schedule = json.loads((DATA / "order.json").read_text())
    assert [j for d, j in schedule if d == "if"] == idx.tolist()
    assert len(schedule) == len(set(map(tuple, schedule))) == 96 * STEPS
    for s in range(STEPS):
        assert Counter(d for d, _ in schedule[96 * s : 96 * (s + 1)]) == COUNTS
    wanted = set(idx.tolist())
    with ref.open() as f:
        refs = {i: json.loads(s) for i, s in enumerate(f) if i in wanted}
    bank = tests()
    assert len(bank) == STEPS * COUNTS["code"]
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    prefix = refs[idx[0].item()]["extra_info"]["ids"][:64]
    with (DATA / "train.jsonl").open() as f:
        for i, (line, (domain, src)) in enumerate(zip(f, schedule, strict=True)):
            r = json.loads(line)
            e = r["extra_info"]
            gt = r["reward_model"]["ground_truth"]
            assert (
                e["index"] == i
                and e["round"] == i // 96
                and 0 < len(e["ids"]) <= 2048
                and e["stops"] == [200002, 200012]
            )
            assert r["data_source"] == domain
            if domain == "if":
                refrow = refs[src]
                assert (
                    r["prompt"] == refrow["prompt"]
                    and r["reward_model"] == refrow["reward_model"]
                    and e["ids"] == refrow["extra_info"]["ids"]
                )
                for name, kw in constraints(gt):
                    verifier(name, kw)
            else:
                assert e["ids"] == prefix + tok.encode(
                    r["prompt"][0]["content"], add_special_tokens=False
                ).ids + [200007, 200006, 173781]
                if domain == "code":
                    assert gt == str(i) and len(bank[gt]["cases"]) >= 2
                if domain == "math":
                    assert gt
    print(
        f"PASS {STEPS} x {COUNTS}, Rerun index, prompt IDs, labels, test bank, model, tokenizer",
        flush=True,
    )
    task = {"entry": "inc", "cases": [[[1], 2], [[3], 4]]}
    io = {"entry": None, "cases": [["3", "4"], ["7", "8"]]}
    assert run(candidate("```python\ndef inc(x):return x+1\n```"), task)[0] == 1
    solution = "```python\nprint(int(input())+1)\n```"
    samples = "Input\n```\n3\n```\nOutput\n```\n4\n```"
    assert run(candidate(samples + "\n" + solution + "\n" + samples), io)[0] == 1
    assert not candidate(solution + "\n" + solution) and not candidate(samples)
    assert candidate("```\nprint(0)\n```") == "print(0)"
    assert run("def inc(x):return x", task)[0] == 0
    assert run("print(int(input())+1)", io)[0] == 1
    for code in [
        "print(4)",
        "import sys;sys.exit(0)",
        'print(open("/etc/passwd").read())',
        "import socket;socket.socket();print(int(input())+1)",
    ]:
        assert run(code, io)[0] == 0
    assert (
        score_other("math", r"\boxed{123}", "123")[0] == 1
        and score_other("math", r"\boxed{125}", "123")[0] == 0
    )
    spec = str(
        [
            {
                "instruction_id": ["keywords:frequency"],
                "kwargs": [{"keyword": "alpha", "frequency": 2, "relation": "at least"}],
            }
        ]
    )
    assert (
        score_other("if", "alpha alpha", spec)[0] == 1 and score_other("if", "beta", spec)[0] == 0
    )
    print(
        "PASS local constraint, math and isolated function/stdio positive and negative tests",
        flush=True,
    )


def main(mode):
    assert __debug__ and ROOT == Path.cwd() and MIX_DIR_OK()
    cmd = command()
    if mode == "plan":
        print(shlex.join(cmd))
        return
    if mode == "config":
        subprocess.run(cmd + ["--cfg", "job"], check=True)
        return
    if mode not in ("check", "train"):
        raise ValueError(mode)
    check()
    if mode == "check":
        return
    hardware = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.used", "--format=csv,noheader,nounits"], text=True
    ).splitlines()
    if len(hardware) != 2 or any(
        "B200" not in row or int(row.split(",")[-1]) > 256 for row in hardware
    ):
        raise RuntimeError("Expected two idle B200s")
    receipt = RUN / "recipe.json"
    info = dict(
        command=cmd[1:],
        data=digest(DATA / "manifest.json"),
        files={p.name: digest(p) for p in sorted(HOME.glob("*.py"))},
    )
    if receipt.exists():
        assert info == json.loads(receipt.read_text()), "Recipe mismatch"
    else:
        with receipt.open("x") as f:
            json.dump(info, f, indent=2)
    print("BEGIN", RUN, flush=True)
    os.execv(cmd[0], cmd)


def MIX_DIR_OK():
    return HOME == ROOT / "runtime" / HOME.name and RUN == ROOT / "results" / HOME.name


if __name__ == "__main__":
    main(sys.argv[1])
