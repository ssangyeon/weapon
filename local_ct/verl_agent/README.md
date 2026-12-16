# GPT-OSS-20B constitutional RL with veRL 0.10.0

Run in Bash from the upstream checkout. Start with free checks. Set `CT_ARM` before sourcing the environment.

```bash
export CT_ARM=local_value_grounded
source local_ct/env.sh
"$TRAIN_PY" local_ct/verl_agent/driver.py --mode config
"$TRAIN_PY" -m local_ct.verl_agent.test_backend
"$TRAIN_PY" local_ct/verl_agent/driver.py --mode smoke
```

* `config` only composes the Hydra config. The CPU test injects a toy completion and checks grouped rewards and gradients against known values.
* `smoke` requires the local dequantized GPT-OSS model and tokenizer. It runs one FSDP2 training step on four test prompts, two completions each, capped at 512 tokens. The local mock judge alternates 0 and 1. No external judge, generated code or pool is involved. A test checkpoint is saved and four held-out loader examples run against the same mock judge. Smoke starts a temporary rank-32 adapter unless `--adapter PATH` is given. Check finite actor loss, gradient norm, `ct_ratio` near 1 and successful weight sync before any paid run. Investigate large ratio deviations before proceeding.
* `prepare` requires rank-32 PEFT files under `results/distillation/training/$CT_ARM/final` and the five s4 prompt pools with train and heldout splits. The two published arms `assigned_rules` and `value_grounded_rules` both use pool `five_rule`. Locally registered equivalents use their own names. The helper records prompt token IDs with the upstream Tinker cookbook renderer, medium reasoning and date 2026-08-20. No Tinker training request is made.
* `train` rebuilds the schedule and invokes the GPT-6.1 Terra judge on eligible examples. This can incur substantial cost. It requires both `OPENAI_API_KEY` and the explicit paid flag. Verify the isolation tests before using the real coding pool.

```bash
"$TRAIN_PY" local_ct/verl_agent/driver.py --mode prepare
# Only after approving the cost of live judging
"$TRAIN_PY" local_ct/verl_agent/driver.py --mode train --allow-paid
```

The run directory is `results/constitution_rl/verl/$CT_ARM`, or `verl_smoke` for smoke. veRL resumes matching checkpoints automatically and retains the last two. Use a fresh `--output DIRECTORY` for changed inputs, adapters or hyperparameters. Scores under `scores/{train,val}/STEP/HASH` are keyed by the complete rollout. Keep them private.

## Training behavior and limits

Four B200 cards default to four TP1 vLLM replicas, prefix caching, 256 sequences per replica, 16,384 batched tokens and 70% memory per rollout engine. FSDP2 uses FP32 training parameters with BF16 mixed precision and dynamic batches of up to 32,768 tokens per GPU. Adapter merging sends full weights at sync to include expert parameters and the output head. This costs extra communication and requires compatible PEFT, FSDP2, and vLLM versions. Adjust `CT_GPU_MEMORY`, `CT_VLLM_MAX_CONCURRENT`, `CT_JUDGE_CONCURRENCY`, and `--gpus` based on measured throughput. The default `CT_ATTN=flash_attention_4` requires a compatible kernel with GPT-OSS attention sinks and packed variable-length sequences. Confirm smoke on the actual installation. No throughput or result parity is assumed.

Each of 60 rounds samples 16 completions for each of 58 seeded prompts, with 20,480 generation tokens maximum. The custom sampler scores whole rounds, drops invalid and uniform rows, then feeds terminal rewards to GRPO with standard deviation normalization disabled. One optimizer step uses the unclipped token-sum importance loss against the recorded rollout log-probabilities. No KL reward, KL loss or entropy bonus is used. The live judge gets final answers. Only the restricted KodCode checker may execute generated tests.

There are differences from the Tinker runner. vLLM sampling and numeric kernels differ. The local optimizer starts fresh from SFT adapter weights. Validation reports binary success. The checkpoint callback selects held-out steps 1, 11, 21, 31, 41, 51 and 60 with two completions per prompt. Keep checkpoint frequency at one for this schedule. All-uniform train rounds stop the job for inspection. Health counters reset on process restart. These differences and newly generated datasets can change metrics.
