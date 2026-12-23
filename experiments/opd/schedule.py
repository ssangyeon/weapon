"""Deterministic prompt assignment and rollout seeds."""

WORLD, STEPS, PROMPTS, EVERY, MAX_NEW, SEED = 4, 64, 96, 8, 8192, 20261005


def requests(rows, step, rank, group):
    # Same first draw seed across both rollout budgets.
    for i in range(rank, PROMPTS, WORLD):
        j = (step - 1) * PROMPTS + i
        for rep in range(group):
            yield rows[j]["ids"], SEED + j * 16 + rep
