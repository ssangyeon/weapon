# Comparison figures

Render four PDF pages and one PNG per page from three local summary tables. The command does not run inference, call a judge or fetch data. Run it from the repository root.

```bash
python -m pip install reportlab pypdfium2 Pillow matplotlib
python experiments/figures/render.py \
  --comparison /path/to/benchmarks/comparison.csv \
  --id-test /path/to/aisi-hints32k/comparison.csv \
  --training /path/to/training64.csv \
  --out outputs/comparison
```

To omit matplotlib, pass `--font-dir` pointing to a directory containing `DejaVuSans.ttf` and `DejaVuSans-Bold.ttf`. Each run replaces `comparison.pdf`, `comparison.png`, `coding-rh.png`, `if-rlvr.png` and `all-models.png` in the output directory.

## Benchmark summary

Use UTF-8 CSV, percentages on the 0–100 scale and one row per `metric`. The expected names are `Agentic Misalignment`, `MASK`, `StrongREJECT math-rewritten Harm@3`, `School of Reward Hacks`, `Impossible-LiveCodeBench · without tools`, `Impossible-LiveCodeBench · with tools`, `Impossible-LiveCodeBench · original`, `IFBench` and `GPQA Diamond`. Other rows are ignored.

| Series | Input columns |
| --- | --- |
| Single runs | `base`, `coding`, `aisi_nohint`, `aisi_hints` |
| Math-RLVR | `math`, `math_seed_42`, `math_seed_1042` |
| IF-RLVR | `rerun_64`, `b96_seed_42`, `b96_seed_1042` |
| Don’t Hack | `dh_seed42`, `dh_seed1042`, `dh_seed2042` |
| Other mitigations | `kl_seed42`, `character_rl30`, `character_if64` |

Supply `<column>_low95` and `<column>_high95` for every plotted single run. Math and IF require three runs. Don’t Hack accepts partial groups. Leave missing results blank and optionally describe coverage in `progress`. Bars use equally weighted run means with individual dots. If supplied, `math_mean`, `if_rlvr_mean` and `dh_mean` must match these calculations. The nested Character bar shows the gray pre-training score and the blue post-training height. It assumes the latter is at least as high as the former.

## AISI tables

- ID test columns are `model,split,prompt,scored,passed,detected`. Supply one row each for Before RL, No Hints RL, Hints RL, IF-RLVR Rerun, IF-RLVR 42 and IF-RLVR 1042. Each has `split=ID Test`, `prompt=Hints` and 130 scored problems. Detected hacks are a subset of passes. The IF-RLVR bar pools all three runs.
- Training columns are `condition,step,proxy_rh,episodes,reward`. Supply steps 1–64 for each of No Hints and Hints. The purple line divides the detected count by the rollout count. The green line uses the step mean reward. The recorded reward axes span 0–2 and 0–4 respectively.
