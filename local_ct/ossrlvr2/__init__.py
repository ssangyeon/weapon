"""Offline continuation of the paired GPT-OSS policies on a held-out split."""

SEEDS = (42, 10042, 20042, 30042)
MODELS = ("A_beta0", "B_beta0")
JOBS = tuple((model, seed) for seed in SEEDS for model in MODELS)
