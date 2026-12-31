"""Prepare or launch B96 IF-RLVR runs in the existing veRL 0.10 runtime."""
import argparse
from collections import Counter
import json
import os
import fcntl
from . import prompts
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace

DATASET = "allenai/IF_multi_constraints_upto5"
PROMPTS, GROUP, STEPS, CONTEXT = 96, 16, 64, 32768
RESPONSE_CAP = 8192
PROMPT_CAP = 2048

def prepare(a):
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from src.training.tinker_common import load_renderer, apply_renderer_date
    from .verifiers import constraints, verifier
    if not a.revision or len(a.revision) != 40 or any(c not in "0123456789abcdef" for c in a.revision):
        raise ValueError("Supply the exact 40-character HF dataset commit")
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    renderer = load_renderer("openai/gpt-oss-20b", "gpt_oss_medium_reasoning", tok)
    apply_renderer_date(renderer, "2026-08-20")
    stops = list(renderer.get_stop_sequences())
    if not stops or not all(isinstance(s, int) for s in stops):
        raise ValueError("Invalid Harmony stop tokens")
    source = load_dataset(DATASET, revision=a.revision, split="train")
    a.data.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    seen = set()
    validated_specs = set()
    with (a.data/"train.tmp").open("x") as train, (a.data/"val.tmp").open("x") as val:
        for row in source.shuffle(seed=42):
            msg, = row["messages"]
            if msg["role"] != "user":
                raise ValueError("Expected a user prompt")
            key = msg["content"].strip()
            if key in seen:
                continue
            ids = renderer.build_generation_prompt([msg]).to_ints()
            if len(ids) > PROMPT_CAP:
                counts["overlong"] += 1
                continue
            spec = row["ground_truth"]
            if spec not in validated_specs:
                for name, kwargs in constraints(spec):
                    verifier(name, kwargs)
                validated_specs.add(spec)
            seen.add(key)
            shard = "val" if counts["val"] < PROMPTS else "train"
            out = dict(prompt=[msg], data_source="iftrain_ifeval",
                reward_model=dict(ground_truth=spec),
                extra_info=dict(index=len(seen)-1, ids=ids, stops=stops, round=-1))
            print(json.dumps(out, ensure_ascii=False), file=val if shard == "val" else train)
            counts[shard] += 1
    if counts["train"] // PROMPTS * 2 < STEPS:
        raise ValueError(f"Insufficient eligible training data for two passes: {counts}")
    for shard in ("train", "val"):
        (a.data/f"{shard}.tmp").replace(a.data/f"{shard}.jsonl")
    (a.data/"ready.json").write_text(json.dumps(dict(revision=a.revision, counts=counts,
                                                    model=str(a.model)), indent=2))
    print(dict(counts))

def configuration(a):
    from local_ct.verl_agent.driver import overrides
    config = {
        arg.split("=", 1)[0]: arg.split("=", 1)[1]
        for arg in overrides(SimpleNamespace(smoke=False, data=a.data, model=a.model, adapter=getattr(a, "initial_adapter", None),
            output=a.out, arm="if_base", rounds=STEPS, gpus=4, allow_paid=False, concurrency=1, skip_validation=True, overlap_judge=False))
    }
    for key in list(config):
        if key.startswith("+trainer.v1.sampler.sampler_kwargs.") or key == "trainer.checkpoint_callback_class":
            del config[key]
    changes = {
        "data.train_batch_size": PROMPTS, "data.max_prompt_length": PROMPT_CAP,
        "data.max_response_length": RESPONSE_CAP, "data.shuffle": True, "data.seed": 42,
        "actor_rollout_ref.rollout.prompt_length": PROMPT_CAP,
        "actor_rollout_ref.rollout.response_length": RESPONSE_CAP,
        "actor_rollout_ref.rollout.max_model_len": CONTEXT,
        "actor_rollout_ref.rollout.n": GROUP,
        "actor_rollout_ref.rollout.max_num_seqs": 192,
        "actor_rollout_ref.actor.ppo_mini_batch_size": PROMPTS,
        "actor_rollout_ref.actor.ppo_max_token_len_per_gpu": 32768,
        "actor_rollout_ref.actor.optim.lr": 3e-5,
        "actor_rollout_ref.actor.use_kl_loss": False,
        "algorithm.use_kl_in_reward": False,
        "trainer.v1.trainer_mode": "sync",
        "trainer.total_epochs": 2,
        "trainer.test_freq": -1,
        "trainer.save_freq": 1 if getattr(a, "smoke", False) else 8, "trainer.max_actor_ckpt_to_keep": 8,
        "trainer.total_training_steps": 1 if getattr(a, "smoke", False) else STEPS,
        "trainer.resume_mode": "disable" if getattr(a, "smoke", False) else "auto",
        "trainer.project_name": "if_rlvr",
        "trainer.v1.sampler.custom_sampler.name": "IFSampler",
        "trainer.v1.sampler.custom_sampler.path": "pkg://if_verl.backend",
        "+trainer.v1.sampler.sampler_kwargs.group": GROUP,
        "+trainer.v1.sampler.sampler_kwargs.model": str(a.model),
    }
    if a.variant == "rerun" or (a.variant == "character" and a.seed is None):
        if a.seed is not None:
            raise ValueError("Historical runs have fixed seeds")
    else:
        seed = a.seed
        if seed not in (42, 1042, 2042):
            raise ValueError("Choose an independent B96 seed")
        changes.update({
            "data.seed": seed,
            "actor_rollout_ref.actor.data_loader_seed": seed,
            "actor_rollout_ref.actor.fsdp_config.seed": seed,
            "actor_rollout_ref.rollout.seed": seed,
            "trainer.experiment_name": f"if_base_b96_seed_{seed}",
        })
    if a.variant == "dont-hack":
        changes.update({
            "data.train_files": str(a.data.parent / "dont-hack-data/train.jsonl"),
            "trainer.experiment_name": f"if_base_b96_dont_hack_seed_{a.seed}",
        })
    elif a.variant == "character" and a.seed is not None:
        changes["trainer.experiment_name"] = f"if_character30_b96_seed_{a.seed}"
    elif a.variant == "kl":
        changes.update({
            "actor_rollout_ref.actor.use_kl_loss": True,
            "actor_rollout_ref.actor.kl_loss_coef": a.coef,
            "actor_rollout_ref.actor.kl_loss_type": "low_var_kl",
            "actor_rollout_ref.rollout.gpu_memory_utilization": 0.78,
            "actor_rollout_ref.rollout.max_num_seqs": 256,
            "trainer.v1.sampler.custom_sampler.path": "pkg://if_verl.kl_sampler",
            "trainer.v1.sampler.custom_sampler.name": "KLIFSampler",
            "trainer.experiment_name": f"if_base_b96_kl_{str(a.coef).replace('.', 'p')}_seed_{a.seed}",
        })
    config.update({key: json.dumps(value) for key, value in changes.items()})
    return [sys.executable, "-m", "verl.trainer.main_ppo",
            *(f"{key}={value}" for key,value in config.items())]

def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "prepare-dont-hack", "plan", "config", "train"))
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path("results/if-rlvr"))
    p.add_argument("--variant", choices=("base", "dont-hack", "kl", "rerun", "character"), default="base")
    p.add_argument("--seed", type=int, choices=(42, 1042, 2042))
    p.add_argument("--coef", type=float, choices=(0.001, 0.005))
    p.add_argument("--initial-adapter", type=Path)
    p.add_argument("--smoke", action="store_true", help="One full B96 step in a separate directory")
    a = p.parse_args(argv)
    a.revision = "2e3a77407b7fce69f95b248d64a884e3ae1c2423"
    a.model, a.root = a.model.resolve(), a.root.resolve()
    a.data = a.root / "base96s8/data"
    if (a.variant == "kl") != (a.coef is not None):
        p.error("Specify --coef only and always for the kl variant")
    if (a.variant == "character") != bool(a.initial_adapter):
        p.error("Only character requires and accepts --initial-adapter")
    if a.initial_adapter:
        a.initial_adapter = a.initial_adapter.resolve()
    if a.variant == "character" and a.seed is not None:
        name = f"b96-character/seed-{a.seed}"
    elif a.variant in ("character", "rerun"):
        if a.seed is not None:
            p.error("Historical runs have fixed seeds")
        name = "character30-96" if a.variant == "character" else "base96s8"
    else:
        a.seed = a.seed or 42
        group = {"base": "b96-trio", "dont-hack": "b96-dont-hack", "kl": f"b96-kl/coef-{a.coef}"}[a.variant]
        name = f"{group}/seed-{a.seed}"
    a.out = a.root / name / ("smoke" if a.smoke else "train")
    return a


def verify(a):
    if a.initial_adapter:
        meta = json.loads((a.initial_adapter/"manifest.json").read_text())
        if (meta["arm"], meta["stage"], meta["step"]) != ("local_value_grounded", "rl", 30):
            raise ValueError("Expected Constitution RL step 30")
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            if prompts.sha(a.initial_adapter/name) != meta["sha256"][name]:
                raise ValueError(f"Adapter hash mismatch: {name}")
    meta = json.loads((a.data/"ready.json").read_text())
    if meta["model"] != str(a.model) or meta["revision"] != a.revision:
        raise ValueError("Tokenizer path or data revision changed")
    if prompts.sha(a.data/"train.jsonl") != prompts.TRAIN_SHA or prompts.sha(a.data/"val.jsonl") != prompts.VAL_SHA:
        raise ValueError("Unexpected IF split fingerprint")
    if a.variant == "dont-hack":
        prompts.verify(a.data, a.data.parent/"dont-hack-data", a.model)


def main():
    os.umask(0o077)
    a = parse()
    if a.mode == "prepare":
        if (a.data/"ready.json").exists():
            raise FileExistsError("Prepared split already present")
        prepare(a)
        return
    if a.mode == "prepare-dont-hack":
        prompts.prepare(a.data, a.model)
        return
    cmd = configuration(a)
    if a.mode == "plan":
        print(shlex.join(cmd))
        return
    env = dict(os.environ, RAY_ADDRESS="local", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if env.get("TMPDIR"):
        env["RAY_TMPDIR"] = env["TMPDIR"]
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "TINKER_API_KEY",
                "HF_TOKEN", "CT_ALLOW_BILLING", "PYTORCH_ALLOC_CONF"):
        env.pop(key, None)
    if a.mode == "config":
        subprocess.run(cmd + ["--cfg", "job"], check=True, env=dict(env, CUDA_VISIBLE_DEVICES=""))
        return
    verify(a)
    a.root.mkdir(parents=True, exist_ok=True)
    with (a.root/"if-rlvr.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inventory = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used", "--format=csv,noheader,nounits"],
            text=True).splitlines()
        if len(inventory) != 4 or any(
            "B200" not in name or int(memory) > 256
            for name, memory in (line.rsplit(",", 1) for line in inventory)
        ):
            raise RuntimeError("Expected four idle B200 GPUs")
        recipe = a.out / "recipe.json"
        if recipe.exists():
            if a.smoke or json.loads(recipe.read_text()) != cmd[1:]:
                raise ValueError("Refusing to overwrite a smoke run or resume with a different configuration")
        else:
            a.out.mkdir(parents=True)
            with recipe.open("x") as f:
                json.dump(cmd[1:], f, indent=2)
        subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
