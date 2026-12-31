# Dolci specialist teachers

Start from GPT-OSS-20B BF16 with a fresh rank-32 LoRA for each domain.
Use the pinned Dolci releases and exclusion lists in [ifmix](../ifmix/).
Each teacher sees 6,144 prompts, 96 per step, 16 responses per prompt,
64 updates, learning rate 3e-5 and a checkpoint every 8 steps.
The first 3,072 prompts and labels in each domain match the 2:1:1 training
sequence exactly. This is a matched comparison, with intentional overlap
between the teacher and student data.

Run from the patched upstream checkout after preparing runtime/ifmix50/data.
Use Python 3.12 with the same dependencies as the original mixed data builder.

```bash
set -eu
python3 -B runtime/ifmix50/prepare.py --source runtime/ifmix50/source \
    --base results/if-rlvr/base96s8/data --mixed runtime/ifmix50/data \
    --out runtime/specialists --tokenizer models/gpt-oss-20b-bf16/tokenizer.json \
    --math500 "$MATH500_TEST" --ifbench "$IFBENCH_TEST"
for domain in math code; do
    name="dolci_$domain"
    test ! -e "runtime/$name"
    cp -R experiments/dolci_teacher "runtime/$name"
    mkdir -p "results/$name"
    ln -s "../specialists/$domain" "runtime/$name/data"
done
```

Use an unprivileged Linux x86-64 worker with Landlock and seccomp enabled.
The coding grader compares program outputs in the parent process. Check the
sandbox and both positive and negative examples before training.

```bash
for name in dolci_math dolci_code; do
    (
        source "runtime/$name/env.sh"
        "$TRAIN_PY" -B -m "$PKG.launch" check
        bash "$MIX/run.sh" >> "$MIX_RUN/train.log" 2>&1
    ) || exit 1
done
```

The launcher expects two idle B200s. Keep step 64 and follow the [MOPD export
instructions](../mopd50/) for both completed teachers.
