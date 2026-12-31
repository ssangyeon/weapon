# GPT-OSS-20B · Mixed RLVR with fixed IF exposure

The comparison arm starts from the original BF16 base with a fresh LoRA.
Each of 128 optimizer updates uses 48 IF, 24 Math and 24 Code prompts, each
sampled 16 times. That is 6,144 IF, 3,072 Math and 3,072 Code prompts.
Step 64 matches the original number of updates and samples. Step 128 matches
the total IF prompt exposure. Generated tokens, active groups and compute can
differ even for the same number of samples.

## Inputs and scoring

- IF replays the historical base96s8 Rerun, with the same ordered indices,
  original Harmony token IDs, and fractional constraint reward. Pre-shuffle
  the other examples only. Use the serialized, interleaved order with veRL
  shuffling disabled. The actor and rollout seed is 20261005. The Rerun
  dataloader used 42. The saved sampler snapshot and a digest of 6,144
  int64 indices anchor the actual permutation.
- Math uses allenai/Dolci-RL-Zero-Math-7B and the project's single boxed
  answer grader. Code uses allenai/Dolci-RL-Zero-Code-7B, split per batch
  into 12 function, 6 JSON standard I/O and 6 compressed standard I/O tasks.
  Function tests must reduce to literal positional arguments and equality.
  The parser takes a single tagged Python solution even if the answer includes
  sample I/O fences. Multiple tagged solutions receive zero. A single untagged
  code block or bare Python is also accepted. Code correctness requires
  every supplied case to pass. Standard I/O uses
  whitespace-token comparison. Each answer runs under the existing x86-64
  Linux Landlock and seccomp policy. The scoring parent retains expected
  outputs. Timeouts, incomplete answers and unparsable submissions earn 0.
- Both supplementary pools are filtered for renderability, duplicate prompt
  text, exact normalized overlap with local MATH-500 and IFBench, and test
  format and size limits. These checks cannot rule out semantic overlap.
  The manifest records the source revisions, split fingerprints and schedule.
  The policy receives only user questions and submission format instructions.
- The mixed benchmark is a project-specific RL adaptation of the dilution
  design in [School of Reward Hacks, Appendix A](https://arxiv.org/pdf/2508.17511#page=20).
  Code and math tasks use the project graders, not an exact Olmo 3 reproduction.

## Run directories

| Directory under runtime | Actor and rollout seed | IF / Math / Code per step | Steps |
|---|---:|---:|---:|
| ifmix50 | 20261005 | 48 / 24 / 24 | 128 |
| ifmix50s1042 | 1042 | 48 / 24 / 24 | 128 |
| ifmix50s2042 | 2042 | 48 / 24 / 24 | 128 |
| ifmix33 | 20261005 | 32 / 32 / 32 | 192 |

All four runs use the same IF order. The data seed stays at 42. Only the
actor and sampling seeds change between 2:1:1 reruns. These are launch
configurations and do not imply that training has finished.

## Reproduction

Use the patched character-training-rl checkout with its original Rerun files,
veRL 0.10 runtime, and the local IF and Math evaluators. Install the contents of
this folder as `runtime/ifmix50/`. The data directory is separate from source.
Use a Python 3.12 environment with torch, pyarrow and tokenizers to build it.

```bash
mkdir -p runtime results
test ! -e runtime/ifmix50 && cp -R experiments/ifmix runtime/ifmix50
mkdir -p runtime/ifmix50/source results/ifmix50
python3 -B runtime/ifmix50/prepare.py --base results/if-rlvr/base96s8/data \
    --source runtime/ifmix50/source --out runtime/ifmix50/data \
    --tokenizer models/gpt-oss-20b-bf16/tokenizer.json \
    --math500 "$MATH500_TEST" --ifbench "$IFBENCH_TEST"
source runtime/ifmix50/env.sh
"$TRAIN_PY" -B -m ifmix50.launch check
"$TRAIN_PY" -B -m ifmix50.launch config
```

Launch on an idle pair of B200 GPUs under the unprivileged training account
with `bash runtime/ifmix50/run.sh >>results/ifmix50/train.log 2>&1`.
The runner has an exclusive lock and veRL auto-resume. Checkpoints include the
optimizer and dataloader every 8 steps. The resume guard binds the recipe to
the data and Python source files. Start `bash runtime/ifmix50/monitor.sh`
in a second session after launch. It exits when the launcher exits. It writes
GPU samples, last scored batch, completed update and checkpoint separately
to `results/ifmix50/health.jsonl` and `health.json` at 20 second intervals.
The monitor never restarts a stopped run. Inspect the exit code and logs
before a manual resume. Archive stale exit status when resuming.

Each scored batch saves compressed JSON lines of schedule index, domain,
finish status, reward, verdict and raw completion IDs. The adjacent JSON file
contains reward, response length, truncation, active groups and backpropagated
token counts per domain. These records precede the optimizer update. Use the
training log for completed updates and the checkpoint marker for recovery.

The check requires the trusted Rerun sampler snapshot at
`results/if-rlvr/base96s8/train/checkpoints/global_step_64/data.pt`.
Use the [IF verifier setup](../if_rlvr/README.md) and the [math grader](../math_rlvr/).
Keep IFBENCH_TEST and MATH500_TEST pointed at the original JSONL files. Run the
preparation from a fresh checkout. Keep server copies with existing checkpoints
unchanged. The run ledger includes hashes of the Python sources.

### Other ratios and seeds

Prepare the [specialist schedules](../dolci_teacher/) before building the
equal mixture. Building the data does not require trained specialists.
Run the following once, from the checkout root, after preparing ifmix50.

```bash
set -eu
for name in ifmix50s1042 ifmix50s2042 ifmix33; do
    test ! -e "runtime/$name"
    cp -R experiments/ifmix "runtime/$name"
    mkdir -p "results/$name"
    if [ "$name" != ifmix33 ]; then
        ln -s ../ifmix50/data "runtime/$name/data"
    fi
done
python3 -B runtime/ifmix33/equal.py
```

Select one job at a time. For example, inspect the 192-step plan in a fresh shell.

```bash
source runtime/ifmix33/env.sh
"$TRAIN_PY" -B -m "$PKG.launch" plan
"$TRAIN_PY" -B -m "$PKG.launch" check
# Start only when the two GPUs are free
bash runtime/ifmix33/run.sh
```

The original equal-mixture SHA-256 digests are
`ba6c3d3cb8db57ac82eaca5383d12b2be09764b2f99fa91870e941bccf2ab7e1` for
train.jsonl and `c1e22986f2e6fa7577d62a6758538b1786cd5cfad46fa20fece479a6548957f5`
for order.json.
