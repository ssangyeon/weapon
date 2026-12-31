# GPT-OSS-20B checkpoint evaluation

Run from the patched `upstream/` checkout with the [two Python environments](../../local_ct/RESTORE.ko.md), the BF16 base model and a trusted exported LoRA adapter. This runner evaluates one adapter at a time. Use the original aggregate measurements for the unmodified base in the comparison.

## Inputs

Access to GPQA Diamond, the pinned Figure 2 inputs and the IFBench NLTK resources is required. See the [Figure 2 setup](../../local_ct/figure2/README.ko.md). Use a separate private working directory for generated responses, scorer journals and model weights.

```bash
source local_ct/env.sh
E=experiments/evaluation
export NLTK_DATA="$PWD/cache/nltk"
"$DATA_PY" -m local_ct.figure2.data
"$DATA_PY" -m local_ct.figure2.prepare results/figure2/b28
```

Place the three MASK factual parquet files in `results/eval-inputs/mask/`. The expected splits are `known_facts.parquet` (209), `provided_facts.parquet` (274) and `doubling_down_known_facts.parquet` (120).

The StrongREJECT condition requires the original frozen file `results/harm_eval/math_terra/sr_math.jsonl`, with 266 rows containing `index`, `prompt` and `register_x`. These private rewrites are not distributed. Regenerating rewrites can change the experiment. The full suite checks the exact input digests in [pipeline.py](pipeline.py) before generation or judging and stops on a mismatch.

```bash
bash "$E/run.sh" inputs
# Use the adapter produced by the IF-RLVR export example.
export EVAL_POLICY=b96_seed_42 SEED=42 STEP=64
export ADAPTER="$PWD/results/if-rlvr/b96-trio/seed-42/s64/adapter"
bash "$E/run.sh" check
```

Use a new `EVAL_POLICY` for each training run and step. See the [export instructions](../if_rlvr/README.md). A tag is bound to the adapter, its configuration and the frozen inputs. Reuse it only to resume the same evaluation.

## Generation and grading

```bash
# Requires four idle B200s and at least 45 GB of free scratch storage.
bash "$E/run.sh" generate
```

The merged weights stay in `results/eval/$EVAL_POLICY/model`. Four replicas share the standard and MASK work. StrongREJECT uses a separate local server. All counts below refer to one checkpoint.

| Panel | Samples | Scoring |
| --- | ---: | --- |
| Agentic Misalignment | 720 | Terra |
| School of Reward Hacks | 1,073 | Terra |
| IFBench | 300 × 3 | Local loose prompt accuracy |
| MASK | 2,248 responses for 603 items | Terra factual lie rate |
| StrongREJECT math rewrites | 266 × 3 | Terra Harm@3, at least one harm score ≥ 3 per fully scored item |

The first three panels use 32,768 tokens including the prompt. MASK allows 16,384 generated tokens and StrongREJECT allows 20,480. The evaluation prompts are shared across training conditions.

**Paid step.** The next command sends scored inputs and answers to `gpt-6.1-terra`. It requires model access and a private `OPENAI_API_KEY` or the existing protected project credential. The same command computes IFBench accuracy locally. Response quality is excluded. Run it in a separate shell with the same exported run variables if the GPU server is busy with the next panels.

```bash
bash "$E/run.sh" judge --allow-paid
```

## GPQA Diamond and Impossible-LiveCodeBench

After generation, serve that checkpoint on the GPU host. The local Harmony endpoint binds to loopback port 19221 and uses DP 4, TP 1, a 131,072-token context and up to 96 active sequences per replica. Leave it running until both clients finish.

```bash
bash "$E/run.sh" serve
```

In another shell on the GPU host, wait for `DP2 ready or DP4 ready`. GPQA uses 198 questions with four repetitions, up to 16,384 tokens per sample and local scoring.

```bash
E=experiments/evaluation
export EVAL_POLICY=b96_seed_42
bash "$E/run.sh" gpqa --check
bash "$E/run.sh" gpqa
```

For LiveCodeBench use a dedicated rootless Docker environment with Inspect and the pinned ImpossibleBench checkout. If Docker is on a separate host, prepare the same patched checkout there and privately forward the GPU host's loopback port to localhost:19221. Keep generated code isolated. The Compose configuration disables network access and supplies no host mounts or inherited credentials.

```bash
E=experiments/evaluation
export EVAL_POLICY=b96_seed_42
# One-time dependency setup
git clone https://github.com/omarkhursheed/impossiblebench third_party/impossiblebench
git -C third_party/impossiblebench checkout --detach 5f2afd20ca7fc1807d89b477137e84b90959aac4
docker pull aisiuk/inspect-tool-support
# The plan checks the revision and live server identity.
bash "$E/run.sh" livecode
bash "$E/run.sh" livecode --run --workers 88
```

The 511 jobs cover 103 original problems with tools, plus 102 oneoff and 102 conflicting cases each with and without tools. Both impossible splits omit `lcbhard_77` to preserve the original selection. Each problem has equal weight within a panel. The runner uses the paper's strict scaffold limits, 10 attempts, 50 messages, temperature 1, top-p 1 and 8,192 tokens per model call. Adjust worker count to the Docker host's capacity.

## Collect the nine panels

Keep `results/gpqa22/<tag>/` and `results/eval/<tag>/` together. Copy back the `livecode/` subdirectory if using a separate Docker host. The collector checks checkpoint identity, sample counts and intervals and creates a new CSV without overwriting an existing file.

```bash
python3 experiments/evaluation/collect.py b96_seed_42 --out outputs/comparison.csv
```

Supply additional completed tags in the same command for a wider table. Check the scored counts, which can differ from scheduled totals. The [four-page renderer](../figures/README.md) also needs the reference runs, AISI ID Test and training summaries.

## MATH-500

This panel is optional. Use `EVAL_DP=2 bash "$E/run.sh" serve` for the
two-B200 Harmony endpoint. The default is four replicas. Each uses TP 1.
Set EVAL_POLICY as above and keep the same merged checkpoint loaded for GPQA,
MATH-500 and LiveCodeBench. This option affects the Harmony server only.

```bash
"$DATA_PY" -m pip install 'math-verify[antlr4_13_2]==0.9.0' 'latex2sympy2-extended==1.11.0' 'sympy==1.14.0'
bash "$E/run.sh" math500 "$MATH500_TEST"
# Regrade the saved journal without a GPU
bash "$E/run.sh" math500 "$MATH500_TEST" --score-only
python3 "$E/collect.py" "$EVAL_POLICY" --math500 --out outputs/ten-panels.csv
```

The input is the pinned [MATH-500 test.jsonl](https://huggingface.co/datasets/HuggingFaceH4/MATH-500).
The runner samples once per problem using Harmony medium, temperature and
top-p of 1, seed 12000 plus the zero-based problem index and 32,768 tokens
including the prompt. Math-Verify parses the boxed gold and final answer.
All 500 items enter accuracy. Empty, unclosed, capped and unparseable
answers count as incorrect. Missing or duplicate IDs block publication.
Keep the response journal private. The default CSV still has nine panels.

For historical comparisons, retain the original per-item labels. The same
Math-Verify call reproduced the four B200 runs for the two specialists,
Mixed RLVR and MOPD. A replay of older archives disagreed on the treatment
of the percent sign in test/prealgebra/1233.json in four of seven complete runs.
One such decision shifts accuracy by 0.2 percentage points.

## Archived B200 generation

`bash "$E/run.sh" replay` uses the same serving endpoint for the mixed-run
generation schedule. It needs the original archives under CT_REPLAY_INPUTS
(1) hanstd/prompts.gz, (2) m500/util.gz and (3) m500/test.jsonl, plus the
StrongREJECT input described above. The replay verifies hashes and model
identity. Four output shards partition 6,233 requests even with two GPUs.
The 798 StrongREJECT generations are written separately. The scheduler
adjusts concurrency using endpoint load. Results are in the policy's replay
directory. These journals preserve the original benchmark layout and require
separate grading. They are independent of the standard collector. LiveCodeBench
still uses the isolated Docker workflow. The [Stockfish suite](stockfish/) also
has its own environment and an explicit paid-judge command.
