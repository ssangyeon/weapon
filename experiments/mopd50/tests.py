from recipe import validate, requests, STEPS, WORLD
from train import test
from collections import Counter

test()
rows = validate()
for step in range(1, STEPS + 1):
    for rank in range(WORLD):
        batch = list(requests(rows, step, rank))
        assert Counter(t[2] for t in batch) == {"if": 24, "math": 12, "code": 12}
    assert len({s for r in range(WORLD) for _, s, _ in requests(rows, step, r)}) == 96
print("PASS frozen teachers, schedule and routing")
