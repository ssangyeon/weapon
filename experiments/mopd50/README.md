# Multi-teacher on-policy distillation

The student starts from GPT-OSS-20B BF16. The frozen step-64 teachers are the
IF Rerun and the two [Dolci specialists](../dolci_teacher/). Each update
routes 48 IF, 24 math and 24 coding prompts to the corresponding teachers.
Each of two ranks samples one fresh student response for each of its 48
prompts. The run uses 128 updates and saves every 8 steps. The teacher and
student use the same token IDs for sampled log probabilities.

Run from a fresh patched upstream checkout. Prepare the [2:1:1 data](../ifmix/)
and specialist data, retain the original Rerun export with its export.json
under results/if-rlvr/base96s8/s64/adapter and retain the specialist step-64
actor checkpoints. The pinned recipe validates adapter hashes, tensor shapes,
the base model and the 12,288-prompt schedule. Use the original mount layout
for export metadata containing absolute paths.

```bash
set -eu
test ! -e runtime/mopd50
cp -R experiments/mopd50 runtime/mopd50
source runtime/mopd50/env.sh
"$TRAIN_PY" -B runtime/mopd50/preflight.py
"$TRAIN_PY" -B runtime/mopd50/convert.py math
"$TRAIN_PY" -B runtime/mopd50/convert.py code
bash runtime/mopd50/run.sh check
bash runtime/mopd50/run.sh smoke
bash runtime/mopd50/run.sh train
```

The smoke and training modes require two free B200s and a compatible
CUDA 13.1, PyTorch and vLLM runtime. A file lock prevents concurrent launches.
The training entry point checks the smoke signature before starting.
Keep checkpoints and run metadata together when resuming. No API judge or
external publication step runs as part of training.
