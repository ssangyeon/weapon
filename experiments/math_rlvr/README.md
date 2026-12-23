# Math-RLVR control

Use the same GPT-OSS-20B model, Harmony medium renderer, veRL 0.10 runtime and four B200s as [IF-RLVR](../if_rlvr/). The control uses 96 MATH prompts × 16 responses per update, 64 steps, an 8,192-token response cap, rank-32 LoRA and learning rate 3e-5. Eight checkpoints are retained per run. No external judge is used.

## Inputs

From the patched upstream checkout, prepare the IF-RLVR B96 data first. The first prompt in `results/if-rlvr/base96s8/data/train.jsonl` checks the renderer and stop tokens. Point `IFBENCH_TEST` at the local IFBench test JSONL with a `prompt` field. The seven EleutherAI/hendrycks_math subject directories must be cached under `MATH_CACHE` (default `cache/hf/datasets/EleutherAI___hendrycks_math`). Each needs the train and test Arrow streams at `<subject>/0.0.0/21a5633873b6a120296cce3e2df9d5550074f4a3/hendrycks_math-{train,test}.arrow`.

Preparation uses test and IFBench prompts only to exclude duplicates. It extracts a single boxed answer from each retained training solution and reserves 96 validation prompts. The recorded split contains 7,284 training prompts. Only exact rational equivalence or veRL's normalized MATH match earns one point. Truncated, empty and ambiguous responses score zero. This verifier can miss symbolic equivalences.

## Commands

```bash
python3 -B experiments/math_rlvr/test_math.py
bash experiments/math_rlvr/run.sh plan 42
export IFBENCH_TEST=/path/to/IFBench_test_wo.jsonl
bash experiments/math_rlvr/run.sh prepare
bash experiments/math_rlvr/run.sh check 42
bash experiments/math_rlvr/run.sh train 42
```

Only `train` launches GPU work. The explicit run argument accepts `original` (default), `42`, `1042` or `2042`. The original used data seed 42 and rollout/FSDP seed 20261005. Numbered runs set the data, actor loader, FSDP and rollout seeds together. The shared preparation shuffle stays fixed. The original and 42 use 192 sequences per GPU at 0.70 memory utilization. The 1042 and 2042 recipes use 256 at 0.78. These are selectable recipes, not a list of runs in the reported mean.

Data and historical outputs live under `results/math-rlvr/base96s8`. Numbered runs use `results/math-rlvr/b96-trio/seed-<seed>`. Running the same train command resumes from the last checkpoint.
