# On-policy distillation from IF-RLVR

Run in the patched upstream checkout. The student starts from BF16 GPT-OSS-20B with a fresh rank-32 LoRA. The teacher shares the frozen base and loads a fixed 64-step IF-RLVR adapter. Each update sums sampled reverse-KL gradients over generated tokens, then divides by the global response-token count. The prompt receives no loss. Responses that hit the 8,192-token cap contribute the tokens generated.

The default budget is 96 prompts × 1 response × 64 updates. `OPD_GROUP=16` matches the IF-RLVR rollout count. AdamW uses a learning rate of 3e-5 and a gradient norm limit of 1. Training saves the adapter and optimizer every eight steps. The two teachers share the student initialization and rollout seed schedule.

## Inputs

Use the checkout's training environment with PyTorch grouped matrix multiplication, FlashAttention 4, PEFT 0.22, vLLM 0.34 and four idle B200 GPUs. For each teacher, stage the original files under `results/if-rlvr/` as follows.

| Teacher | Run directory | Adapter relative to run |
| --- | --- | --- |
| original | base64 | adapter |
| rerun | base96s8 | s64/adapter |

The run must contain `data/train.jsonl` and `train/checkpoints/global_step_64/data.pt`. The adapter must include `export.json`, `adapter_config.json` and `adapter_model.safetensors`. The sampler snapshot reconstructs the teacher's exact 6,144-prompt order. The published code does not contain the weights or training data.

For an independently exported teacher with the same B96 data, sampler order and adapter configuration, set `OPD_TEACHER=local`, `OPD_RUN_DIR`, `OPD_ADAPTER` and `OPD_SHA256` (the expected adapter file digest). Use a separate checkout for each local teacher. Resume requires the original code, settings and checkpoint hashes.

## Commands

```bash
python3 -B experiments/opd/test_schedule.py
bash experiments/opd/run.sh check
bash experiments/opd/run.sh smoke
bash experiments/opd/run.sh train
OPD_TEACHER=rerun bash experiments/opd/run.sh train
```

The schedule test only needs Python. The CPU check also verifies the teacher, gradients and optimizer restore. The GPU smoke test discards two updates and probes the full 2,048 + 8,192 context. Training repeats that test if its signature changes. Leave packing off for the recorded setting. Logs and checkpoints are written beneath `results/oss20-ifopd/`.
