"""Run from the upstream checkout after sourcing local_ct/env.sh."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["plan", "config", "prepare", "smoke", "train"], default="plan")
    p.add_argument("--allow-paid", action="store_true")
    p.add_argument("--arm", default=os.getenv("CT_ARM", "local_value_grounded"))
    p.add_argument("--model", type=Path, default=os.getenv("CT_MODEL", "models/gpt-oss-20b-bf16"))
    p.add_argument("--adapter", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--gpus", type=int, default=int(os.getenv("CT_GPUS", 4)))
    p.add_argument("--concurrency", type=int, default=int(os.getenv("CT_JUDGE_CONCURRENCY", 50)))
    p.add_argument("--rounds", type=int, default=60)
    a = p.parse_args()
    a.smoke = a.mode == "smoke"
    if not a.smoke and not a.adapter:
        a.adapter = Path("results/distillation/training") / a.arm / "final"
    if a.mode == "train":
        if not a.allow_paid: p.error("Live training requires --allow-paid")
        from local_ct.provider import guard
        os.environ.update(CT_ALLOW_BILLING="1", CT_API_STAGE="rl", CT_LUNA_EFFORT="none")
        guard()
    if a.allow_paid and a.mode != "train":
        p.error("--allow-paid only applies to train")
    if a.smoke:
        a.rounds = 1
    if not 1 <= a.rounds <= 60 or a.gpus not in (1, 2, 4) or a.concurrency <= 0:
        p.error("Choose 1..60 rounds, 1/2/4 GPUs and positive concurrency")
    a.output = (a.output or Path("results/constitution_rl") /
                ("verl_smoke" if a.smoke else "verl") / a.arm).resolve()
    a.model = a.model.resolve()
    a.data = a.output / "data"
    return a


def overrides(a):
    prompts, n, prompt_len, resp_len = (4, 2, 1024, 512) if a.smoke else (58, 16, 12288, 20480)
    args = []

    def add(prefix, **kwargs):
        for k, value in kwargs.items():
            if isinstance(value, (str, Path)):
                literal = json.dumps(str(value))
            else:
                literal = json.dumps(value, separators=(",", ":"))
            args.append(f"{prefix}.{k}={literal}")

    add("data", train_files=a.data / "train.jsonl", val_files=a.data / "val.jsonl",
        train_batch_size=prompts, max_prompt_length=prompt_len, max_response_length=resp_len,
        shuffle=False, filter_overlong_prompts=False, dataloader_num_workers=2)
    add("algorithm", adv_estimator="grpo", norm_adv_by_std_in_grpo=False, use_kl_in_reward=False,
        **{"rollout_correction.bypass_mode": True})
    model = "actor_rollout_ref.model"
    add(model, path=a.model, lora_rank=32, lora_alpha=32, use_fused_kernels=False,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "lm_head"],
        external_lib="local_ct.verl_agent.ct_loss", **{"lora.merge": True})
    add("+" + model, target_parameters=["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
        **{"override_config.attn_implementation": os.getenv("CT_ATTN", "flash_attention_4")})
    if a.adapter:
        add(model, lora_adapter_path=a.adapter.resolve())
    actor = "actor_rollout_ref.actor"
    add(actor, strategy="fsdp2", ppo_epochs=1, ppo_mini_batch_size=prompts, use_dynamic_bsz=True,
        ppo_max_token_len_per_gpu=4096 if a.smoke else 32768,
        loss_agg_mode="token-sum", use_kl_loss=False, entropy_coeff=0.)
    add(actor + ".fsdp_config", strategy="fsdp2", seed=20261005, model_dtype="fp32")
    add(actor + ".policy_loss", loss_mode="ct_importance")
    add(actor + ".optim", lr=3e-5, weight_decay=0., betas=[.9, .95], clip_grad=1.)
    add("+" + actor + ".checkpoint", save_lora_only=True)
    rollout = "actor_rollout_ref.rollout"
    add(rollout, name="vllm", tensor_model_parallel_size=1,
        gpu_memory_utilization=float(os.getenv("CT_GPU_MEMORY", ".70")),
        max_num_seqs=8 if a.smoke else int(os.getenv("CT_VLLM_MAX_CONCURRENT", 256)),
        max_model_len=prompt_len + resp_len, max_num_batched_tokens=2048 if a.smoke else 16384,
        calculate_log_probs=True, temperature=1., top_p=1., n=n, seed=20261005)
    if a.smoke: add(rollout, enforce_eager=True)
    add(rollout + ".val_kwargs", n=2, do_sample=True, temperature=1., top_p=1.)
    add(rollout + ".agent", default_agent_loop="ct_harmony", agent_loop_config_path=HERE / "agent.yaml")
    add("trainer", nnodes=1, n_gpus_per_node=a.gpus, total_epochs=1, total_training_steps=a.rounds,
        project_name="character_training", experiment_name=a.arm, logger=["console"],
        val_before_train=False, test_freq=10, save_freq=1,
        max_actor_ckpt_to_keep=2, default_local_dir=a.output / "checkpoints",
        checkpoint_callback_class="local_ct.verl_agent.ct_backend.HeldoutSchedule",
        resume_mode="disable" if a.smoke else "auto")
    add("trainer.v1.sampler.custom_sampler", name="ConstitutionSampler",
        path="pkg://local_ct.verl_agent.ct_backend")
    add("+trainer.v1.sampler.sampler_kwargs", arm=a.arm, model=a.model, output=a.output,
        smoke=a.smoke, allow_paid=a.allow_paid, concurrency=a.concurrency)
    return args


def main():
    a = parse_args()
    cmd = [sys.executable, "-m", "verl.trainer.main_ppo", *overrides(a)]
    if a.mode == "plan":
        print(shlex.join(cmd))
        return
    env = dict(os.environ, RAY_ADDRESS="local", HF_HUB_OFFLINE="1")
    env.pop("PYTORCH_ALLOC_CONF",None)
    if os.environ.get("TMPDIR"): env["RAY_TMPDIR"]=os.environ["TMPDIR"]
    if a.mode != "train":
        for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "TINKER_API_KEY"):
            env.pop(key, None)
    if a.mode == "config":
        subprocess.run(cmd + ["--cfg", "job"], env=env, check=True)
        return
    cfg = json.loads((a.model / "config.json").read_text())
    if cfg.get("model_type") != "gpt_oss" or cfg.get("quantization_config"):
        raise ValueError("Expected local dequantized GPT-OSS")
    if a.adapter:
        adapter = json.loads((a.adapter / "adapter_config.json").read_text())
        if adapter.get("r") != 32 or not (a.adapter / "adapter_model.safetensors").is_file():
            raise ValueError("Expected a PEFT rank-32 SFT checkpoint")
    subprocess.run([os.getenv("DATA_PY", ".venv/bin/python"), str(HERE / "prepare.py"),
                    "--arm", a.arm, "--model", str(a.model), "--output", str(a.data),
                    "--rounds", str(a.rounds), *(["--smoke"] if a.smoke else [])], env=env, check=True)
    if a.mode != "prepare":
        subprocess.run(cmd, env=env, check=True)


if __name__ == "__main__":
    main()
