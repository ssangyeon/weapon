"""Run names lock optimizer seeds, per-step counts and fixed IF exposure."""


def settings(name):
    seed = {"ifmix50": 20261005, "ifmix50s1042": 1042, "ifmix50s2042": 2042, "ifmix33": 20261005}[
        name
    ]
    counts = (
        {"if": 32, "math": 32, "code": 32}
        if name == "ifmix33"
        else {"if": 48, "math": 24, "code": 24}
    )
    return seed, 6144 // counts["if"], counts
