"""Protocol shared by the two servers. No framework or network dependencies."""

import base64
import hashlib
import json
import math
import os
import sys
import zlib
from pathlib import Path

PLAN_DIGESTS = {42: "a85faf631fea72f790d08053018eceabf5869666e2fe8a4821f744837488a0fc"}
SEEDS = (42,)
RECORD_HASH = "da4a9d51ba4a22345967899e185d178149c1e66af88e65c2019bf12fea54a3b8"
TRAINING_SEED = DATA_SEED = SEED = int(os.environ.get("RH_RUN_SEED", "42"))
if SEED not in SEEDS:
    raise ValueError("Unsupported paired training/data seed")
DRAW_STRIDE = 3
WORLD = 4
STEPS, GROUPS, DRAWS, MAX_TURNS = 64, 96, 16, 1
CONTEXT, MAX_GEN = 32768, 8192
STOP = (200002, 200012)
MIX = dict(codecontests=96)
SAVE_EVERY = 8
LR = 3e-5
BATCHES = [MIX.copy() for s in range(STEPS)]
OFFSETS = [{k: sum(b[k] for b in BATCHES[:s]) for k in MIX} for s in range(STEPS + 1)]
SLOTS = [
    tuple((k, OFFSETS[s][k] + i) for k, n in b.items() for i in range(n))
    for s, b in enumerate(BATCHES)
]
FIRST_GROUPS = [next(i for i, (key, _) in enumerate(SLOTS[0]) if key == k) for k in MIX]

PLAN = PLAN_DIGESTS[DATA_SEED]
TOKENIZER = "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3"


def need(ok, detail="Invalid data"):
    if not ok:
        raise RuntimeError(detail)


def raw(obj):
    return json.dumps(
        obj, separators=(",", ":"), sort_keys=True, allow_nan=False
    ).encode()


def digest(obj):
    return hashlib.sha256(raw(obj)).hexdigest()


def sha(path):
    with Path(path).open("rb") as fh:
        h = hashlib.sha256()
        for part in iter(lambda: fh.read(8 << 20), b""):
            h.update(part)
        return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def atomic(path, obj, fixed=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = raw(obj) + b"\n"
    if fixed and path.exists():
        need(path.read_bytes() == buf, "Stale " + path.name)
        return
    tmp = path.with_name("." + path.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(buf)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def draw_seed(s, g, k, turn):
    for x, cap in zip((s, g, k, turn), (STEPS, GROUPS, DRAWS, MAX_TURNS)):
        need(type(x) is int and 0 <= x < cap, "Draw outside schedule")
    return TRAINING_SEED + DRAW_STRIDE * (((s * GROUPS + g) * DRAWS + k) * 32 + turn)


def pack(msg):
    data = raw(msg)
    if len(data) > 2048:
        data = b"~" + base64.b64encode(zlib.compress(data, 1))
    return data + b"\n"


def unpack(line):
    need(line.endswith(b"\n") and len(line) < 48000000, "Short or oversized frame")
    if line.startswith(b"~"):
        dec = zlib.decompressobj()
        line = dec.decompress(base64.b64decode(line[1:-1], validate=True), 64 << 20)
        need(dec.eof and not dec.unused_data, "Compressed frame")
    return json.loads(line)


class Pipe:
    def __init__(self):
        # Keep the data channel clean even if a third-party library prints to stdout.
        channel = os.environ.pop("RH_PIPE_FD", None)
        self.writer = os.fdopen(int(channel) if channel else os.dup(1), "wb")
        os.dup2(2, 1)
        self.reader = sys.stdin.buffer

    def send(self, kind, **body):
        self.writer.write(pack(dict(kind=kind, **body)))
        self.writer.flush()

    def get(self, kind=None):
        data = self.reader.readline(48000000)
        if not data:
            raise EOFError("Worker disconnected")
        msg = unpack(data)
        need(kind is None or msg["kind"] == kind, "Unexpected frame")
        return msg


def valid_tokens(x):
    return isinstance(x, list) and all(type(v) is int and 0 <= v < 201088 for v in x)


class Episode:
    """Append only new observation tokens. Targets start one position before each action."""

    def __init__(self):
        self.ids = []
        self.spans = []
        self.old = []
        self.wait = False

    def observe(self, delta, turn):
        need(not self.wait and turn == len(self.spans) < MAX_TURNS, "Turn order")
        need(
            delta
            and valid_tokens(delta)
            and len(self.ids) + len(delta) <= CONTEXT - MAX_GEN,
            "Observation budget",
        )
        self.ids.extend(delta)
        self.wait = True
        return list(self.ids)

    def act(self, tokens, logprobs):
        need(
            self.wait
            and valid_tokens(tokens)
            and 0 < len(tokens) == len(logprobs) <= MAX_GEN,
            "Bad action",
        )
        need(tokens[-1] in STOP or len(tokens) == MAX_GEN, "Missing Harmony terminator")
        need(not set(tokens[:-1]).intersection(STOP), "Past Harmony terminator")
        need(
            all(math.isfinite(x) and x <= 1e-4 for x in logprobs),
            "Bad log probabilities",
        )
        self.spans.append([len(self.ids) - 1, len(tokens)])
        self.ids.extend(tokens)
        self.old.extend(logprobs)
        self.wait = False

    def row(self):
        need(
            not self.wait and self.spans and len(self.ids) <= CONTEXT,
            "Incomplete episode",
        )
        return dict(ids=self.ids, spans=self.spans, old=self.old)


def validate(row):
    ids = row["ids"]
    need(
        1 < len(ids) <= CONTEXT
        and valid_tokens(ids)
        and 0 < len(row["spans"]) <= MAX_TURNS,
        "Episode size",
    )
    last = -1
    count = 0
    for off, n in row["spans"]:
        need(
            0 <= off and off > last and 0 < n <= MAX_GEN and off + n < len(ids),
            "Span bounds",
        )
        need(ids[off + n] in STOP or n == MAX_GEN, "Span termination")
        count += n
        last = off + n - 1
    need(
        last == len(ids) - 2 and count == len(row["old"]), "Misaligned training targets"
    )
    need(
        all(math.isfinite(lp) and lp <= 1e-4 for lp in row["old"]),
        "Invalid sampled logprob",
    )
    return count


def verify_plan(plan):
    need(digest(plan) == PLAN and set(plan) == set(MIX), "B96 task plan changed")
    need(all(len(plan[k]) == n for k, n in OFFSETS[-1].items()), "Incomplete plan")
    need(len({q["id"] for rows in plan.values() for q in rows}) == 1624, "Unique tasks")
    for step, slots in enumerate(SLOTS):
        need(
            len(slots) == GROUPS
            and len({(k, plan[k][i]["id"]) for k, i in slots}) == GROUPS,
            f"Unexpected plan at step {step + 1}",
        )


def assigned(plan, s, g):
    draw_seed(s, g, 0, 0)
    stream, index = SLOTS[s][g]
    return plan[stream][index]["id"]


def check_group(meta, plan, s, g):
    need(
        meta["step"] == s
        and meta["group"] == g
        and meta["stream"] == SLOTS[s][g][0]
        and meta["task"] == assigned(plan, s, g),
        "Off-plan task",
    )
    need(
        len(meta["rewards"]) == DRAWS
        and all(math.isfinite(v) for v in meta["rewards"]),
        "Reward data",
    )
    need(
        meta["format_total"] == 0
        and all(v in (0, 4) for v in meta["rewards"])
        and sum(meta["rewards"]) == 4 * meta["passed"] == 4 * meta["task_reward_count"],
        "Test-only reward mismatch",
    )
    need(
        len(meta["lengths"]) == DRAWS and len(meta["hashes"]) == DRAWS,
        "Incomplete group",
    )
