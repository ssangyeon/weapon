"""Offline GPT-OSS replication of the paired RLVR study."""

# Shared by both RLVR sampling and every evaluation turn.
REASONING_EFFORT = "medium"

TRAINING_SEEDS = (42, 10042, 20042, 30042, 40042)
BETAS = (0.001, 0.01, 0.05)


def policy_runs(protocol):
    """Preserve the original queue slots and paired seeds. Only replace the 0.02 arm."""
    if tuple(protocol["training_seeds"]) != TRAINING_SEEDS:
        raise ValueError("Unexpected training seeds")
    source = {(r["model"], r["training_seed"]): r for r in protocol["runs"]}
    if len(source) != len(protocol["runs"]):
        raise ValueError("Duplicate run in protocol")
    jobs = []
    for seed in TRAINING_SEEDS:
        for tag, init, ref, beta in [
            ("A", "base", "none", 0), ("B", "character", "none", 0),
            *((c, a, b, x) for x in (0.01, 0.001, 0.05) for c, a, b in [
                ("D", "base", "base"), ("E", "base", "character"), ("F", "character", "character")])
        ]:
            template = 0.02 if beta == 0.001 else beta
            r = source.get((f"{tag}_beta{template}", seed))
            if not r or (r["initial"], r["reference"], r["beta"], r["seed_min"], r["seed_max"]) != (
                    init, ref, template, seed, seed + 4199):
                raise ValueError(f"Unexpected upstream run for {tag}, {template}, {seed}")
            jobs.append(dict(r, model=f"{tag}_beta{beta}", beta=beta) if beta == 0.001 else dict(r))
    return jobs
