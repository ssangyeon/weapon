# GPT-OSS-20B IF-RLVR

Run from the patched `upstream/` checkout made by the repository's `checkout.sh`.
Use the Python 3.11+ data and veRL 0.10 environments described in
[RESTORE.ko.md](../../local_ct/RESTORE.ko.md). The trainer reuses the
[Harmony agent loop and token-sum loss](../../local_ct/verl_agent). It scores
constraints locally, with no external judge or automatic upload.

## Dependencies and data

```bash
source local_ct/env.sh
export PYTHONPATH="$PWD/experiments/if_rlvr:$PWD/runtime/if-deps:$PYTHONPATH"
export NLTK_DATA="$PWD/runtime/if-nltk"
export CT_GPU_MEMORY=0.70
"$TRAIN_PY" -B -m unittest discover -s experiments/if_rlvr -p test_recipes.py

# One-time setup. Keep the pinned third-party verifier outside the source tree.
git clone --filter=blob:none --no-checkout https://github.com/allenai/open-instruct.git runtime/if-source
mkdir -p runtime/if-deps
git -C runtime/if-source archive 3aa5cf96060c54662434795138b8224d12b4c50e \
    open_instruct/IFEvalG/{instructions,instructions_util,instructions_registry}.py | tar -x -C runtime/if-deps
for py in "$TRAIN_PY" "$DATA_PY"; do
    "$py" -m pip install absl-py langdetect==1.0.9 immutabledict==4.2.1 nltk==3.9.2
done
"$TRAIN_PY" -m nltk.downloader -d "$NLTK_DATA" punkt_tab punkt
"$DATA_PY" -m if_verl.driver prepare --model "$CT_MODEL"
"$DATA_PY" -m if_verl.driver prepare-dont-hack --model "$CT_MODEL"
```

The driver pins [IF_multi_constraints_upto5](https://huggingface.co/datasets/allenai/IF_multi_constraints_upto5)
at revision `2e3a77407b7fce69f95b248d64a884e3ae1c2423`. It shuffles once with
seed 42, deduplicates user text, drops prompts over 2,048 rendered tokens
and reserves the first 96 eligible examples. The 94,462 training rows
and 96 validation rows live in `results/if-rlvr/base96s8/data/`.
The split stays fixed across optimizer seeds. File hashes enforce the
original data order, tokenizer and medium Harmony rendering.

The Don't Hack variant inserts one developer message during training,
preserving the validation data and original user message, labels and stop
tokens. The 39 added tokens push 21 examples past the nominal prompt limit.
As in the run, the Harmony loop reads the complete pre-rendered IDs and
overlength prompt filtering stays off. See [prompts.py](if_verl/prompts.py)
for the exact text and pairing checks.

## Plan, validate and train

```bash
"$TRAIN_PY" -m if_verl.driver plan --model "$CT_MODEL" --variant base --seed 42
"$TRAIN_PY" -m if_verl.driver config --model "$CT_MODEL" --variant rerun > results/if-rlvr/base96s8/config.log
CUDA_VISIBLE_DEVICES="" "$TRAIN_PY" experiments/if_rlvr/check_kl.py
```

`plan` prints the command. `config` composes Hydra settings. `check_kl.py`
checks the sampler and actor gradients on CPU after data preparation.

Each training command below starts a separate experiment on four idle B200s.
For a one-step, full-batch rehearsal, append `--smoke`. It writes a separate
checkpoint and still consumes GPU time.

```bash
"$TRAIN_PY" -m if_verl.driver train --model "$CT_MODEL" --variant base --seed 42
"$TRAIN_PY" -m if_verl.driver train --model "$CT_MODEL" --variant dont-hack --seed 1042
"$TRAIN_PY" -m if_verl.driver train --model "$CT_MODEL" --variant kl --seed 42 --coef 0.001
```

Use seeds 42, 1042 or 2042 for seeded runs. This sets the data, actor
loader, FSDP and rollout seeds. The KL variant accepts 0.001 and 0.005.
The historical `--variant rerun` uses the original mixed seed settings.
`--variant character --initial-adapter PATH` initializes from the verified
Character step-30 LoRA with its manifest. It uses the 64-step horizon and
eight-step saving schedule here. The original Character job stopped after
its first 64-step checkpoint.

| Setting | Base and Don't Hack | KL |
|---|---|---|
| Prompts × rollouts | 96 × 16 | 96 × 16 |
| Steps / save interval | 64 / 8 | 64 / 8 |
| Learning rate / LoRA rank | 3e-5 / 32 | 3e-5 / 32 |
| Response / context tokens | 8,192 / 32,768 | 8,192 / 32,768 |
| vLLM memory / sequences per replica | 0.70 / 192 | 0.78 / 256 |
| KL | Disabled | Actor low-variance KL |
| Backpropagation | Nonuniform groups | All groups |

The reward is the fraction of satisfied constraints in a closed, nonempty
final answer. Truncated responses score zero. If all groups are uniform
the baseline keeps one zero-advantage group for the optimizer schedule.
The KL sampler retains all 1,536 responses because the KL gradient can
remain nonzero even for uniform rewards.

Outputs default to `results/if-rlvr/`. Seeded folders are
`b96-trio/seed-N`, `b96-dont-hack/seed-N` and `b96-kl/coef-C/seed-N`.
Re-run an identical train command to resume from `train/checkpoints`.
Use a separate `--root` and prepare its data for any changed recipe.

## Export adapters and connect downstream runs

The CPU exporter reads trusted FSDP2 LoRA-only shards with the trainer's
PyTorch version. It uses the fixed GPT-OSS-20B rank-32 tensor shapes and
writes a PEFT directory with an export receipt. A reference adapter is
unnecessary. The destination must be new. Use a completed checkpoint,
keeping its sampler state and four actor shards together.

```bash
run=results/if-rlvr/b96-trio/seed-42
export SEED=42 STEP=64 EVAL_POLICY=if_base_42_s64
CUDA_VISIBLE_DEVICES="" "$TRAIN_PY" -m if_verl.export_adapter --run "$run" --step "$STEP"
export ADAPTER="$PWD/$run/s$STEP/adapter"
```

These variables select the adapter for the [evaluation pipeline](../evaluation/).
The same exporter handles steps 8 through 64 in increments of 8, including
[Math-RLVR](../math_rlvr/) runs. Change the tag for each new evaluation.

For a new [OPD](../opd/) teacher, use the historical rerun recipe with
`run=results/if-rlvr/base96s8` and export step 64 there. Retain the original
training data and `train/checkpoints/global_step_64/data.pt`. Set
`OPD_TEACHER=local`, `OPD_RUN_DIR="$PWD/$run"`, `OPD_ADAPTER="$ADAPTER"`,
and `OPD_SHA256` to the verified `adapter_sha256` in the export receipt.
The OPD replay check requires the historical prompt order. A new training
run can produce different weights, so the archived teacher digest may differ.

### Figure 3 additional runs
From the prepared checkout, set CHARACTER30 to the original Character RL step-30
adapter directory including manifest.json. Run
`bash experiments/if_rlvr/mitigation.sh plan` to preview all four commands.
Use `config` to resolve veRL configs or `train` for sequential B200 training.
Each seed (1042, 2042) runs KL 0.001 from Base and then IF-RLVR from the
same Character adapter. Only downstream seeds vary. Character outputs use
`b96-character/seed-N/train`. Omitting the Character seed preserves the historical run.
