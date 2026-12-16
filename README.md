# Character training on four B200 GPUs

This repository provides a local GPT-OSS-20B training backend for the [character training paper](https://arxiv.org/abs/2611.16069). It extends [safety-research/character-training-rl](https://github.com/safety-research/character-training-rl/tree/781153fe6117d8cb9686a207b4e9e29f403290d1) at the pinned MIT-licensed revision. It contains the local implementation, tests, reference constitutions, and patches to that revision.

The default experiment uses the paper's `value_grounded_rules` text under the registered name `local_value_grounded`. The experimental constitution explicitly favors American interests. The default pipeline stops at supervised fine-tuning. A separate veRL path supports later experiments.

## Setup

Clone this repository and run the following from its root on a Linux machine with Python 3.12, CUDA 13, git and uv.

```bash
bash checkout.sh
cd upstream
```

The script creates a new checkout and applies the patches. Follow the [installation guide in Korean](local_ct/RESTORE.ko.md) starting at `mkdir -p logs runtime models cache` to install the two environments and prepare data. Once installed, the following checks make no paid requests.

```bash
bash local_ct/check.sh
bash local_ct/run.sh --list
```

See the [run guide](local_ct/README.ko.md), [verification notes](local_ct/VERIFICATION.ko.md), [code execution limits](local_ct/ISOLATION.md), and [preference evaluation guide](local_ct/evalagent/README.md).

- SDF and context distillation use rank-32 PEFT adapters, BF16 GPT-OSS weights and PyTorch DDP. The teacher uses local vLLM and Harmony token IDs.
- SDF uses GPT-6.2 Sol for planning and document generation. GPT-6.1 Terra judges attribution for each complete document. SFT data generation and filtering and the optional RL judge use GPT-6 Luna. OpenAI API charges apply. Use `bash local_ct/run.sh --sdf-only --list` to inspect SDF only. Model training runs locally. No trained model, credential or generated dataset is included.
- With a server Hugging Face login, production adapters from SDF and SFT are automatically published to the **public** [sangyon/weapon](https://huggingface.co/sangyon/weapon) repository. Check the destination before training. Offline smoke tests never publish.
- Full training and reproduction of the paper's metrics have not been verified. The integration checks use small artificial examples and simulated judge feedback.
- The [dataset repository](https://huggingface.co/datasets/sangyon/weapon) contains the stage tables and provenance manifest. The [optional public dataset publisher](local_ct/datasets_pub) validates Parquet files and verifies their Hub digests. It requires a server-side opt-in and never initiates training or generation.
- The [supplemental SDF runner](local_ct/extra_sdf.py) verifies the original 18,000 requests against the 55,500 manifest entries before generating the remaining 37,500 in separate batches. Use `bash local_ct/extra_sdf.sh` to check the selection locally. Only `--allow-paid` starts generation and attribution. [The merger](local_ct/expanded_merge.py) validates the two sets and restores the original seeded order before corpus construction.
