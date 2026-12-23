"""Offline tests. No GPU, raw answer logging, training run or external service needed."""

import os, tempfile
from types import SimpleNamespace
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock
import torch
from train import objective, test, fixed_teacher, save, restore, weights
from recipe import validate, requests
from execution import config, options, signature, reduce
from packing import rebalance, tensors, packed_step
from packing import teacher_step
from copy import deepcopy

torch.manual_seed(42)
test()
data = validate()
assert len(data) == len({r["index"] for r in data}) == 6144
assert all(0 < len(r["ids"]) <= 2048 and r["stops"] == data[0]["stops"] for r in data)
print("PASS prompt plan, max prompt", max(len(r["ids"]) for r in data))


class Collective:
    def __init__(self):
        self.b = Barrier(4, timeout=12)
        self.lock = Lock()
        self.x = []

    def allreduce(self, ts):
        with self.lock:
            self.x.append(ts[0].clone())
        n = self.b.wait()
        ts[0].copy_(torch.stack(self.x).sum(0))
        self.b.wait()
        if not n:
            self.x = []
        self.b.wait()
        return self

    def wait(self):
        pass


group = Collective()
with tempfile.TemporaryDirectory() as tmp:
    os.environ["OPD_IPC"] = tmp

    def run(rank):
        rows = [([i] + [1] * (4 + rank * 8 + i % 3), 3) for i in range(rank, 1536, 4)]
        ps = [torch.nn.Parameter(torch.full((3, 2), 1.0)), torch.nn.Parameter(torch.ones(2))]
        for p in ps:
            p.grad = torch.full_like(p, float(rank + 1))
        reduce(group, ps)
        assert all((p.grad == 10).all() for p in ps)
        return rebalance(rows, rank, 1, group, 4, "cpu")

    with ThreadPoolExecutor(4) as pool:
        jobs = list(pool.map(run, range(4)))
    assert sorted(x[0] for rows in jobs for x, k in rows) == list(range(1536)) and not list(
        Path(tmp).iterdir()
    )
print("PASS simulated four-rank load balancing, gradient sums and scratch cleanup")


class Body(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(64, 12)

    def forward(self, input_ids, position_ids=None, cu_seq_lens_q=None, **kw):
        boundaries = [0, input_ids.shape[1]] if cu_seq_lens_q is None else cu_seq_lens_q.tolist()
        pieces = []
        for a, b in zip(boundaries, boundaries[1:]):
            if position_ids is not None:
                assert position_ids[0, a:b].tolist() == list(range(b - a))
            pieces.append(self.emb(input_ids[:, a:b]).cumsum(1))
        return SimpleNamespace(last_hidden_state=torch.cat(pieces, dim=1))


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Body()
        self.lm_head = torch.nn.Linear(12, 64)


m = Net()
base = deepcopy(m)
rows = [
    ([1, 5, 7, 10, 11], 2, [-1.0, -2.0, -4.0]),
    ([34, 21], 1, [-0.2]),
    ([14, 3, 26, 8, 11, 12, 0], 4, [-1.5, -2.0, -2.5]),
]
n = sum(len(t) for _, _, t in rows)
kl = 0
for x, k, t in rows:
    z = base.model(input_ids=torch.tensor([x[:-1]])).last_hidden_state[0, k - 1 :]
    s = base.lm_head(z).log_softmax(-1).gather(1, torch.tensor(x[k:])[:, None]).flatten()
    kl += float((s.detach() - torch.tensor(t)).sum())
    (objective(s, torch.tensor(t)) / n).backward()
jobs = [(x, k) for x, k, t in rows]
features = tensors(jobs, "cpu")
teacher = torch.tensor([v for x, k, t in rows for v in t])
opt = packed_step(m, features, teacher, n, "cpu", chunk=2, check=jobs)
assert abs(kl - opt.item()) < 1e-5
for p, q in zip(m.parameters(), base.parameters(), strict=True):
    torch.testing.assert_close(p.grad, q.grad, rtol=1e-5, atol=1.0e-6)
print("PASS packed vs individual response loss and all gradients")
for g in (1, 16):
    seeds = set()
    for step in range(1, 65):
        seen = []
        for rank in range(4):
            draws = list(requests(data, step, rank, g))
            assert len(draws) == 24 * g
            for ids, seed in draws:
                assert seed not in seeds
                seeds.add(seed)
            seen.extend(id(x) for x, _ in draws)
        assert len(set(seen)) == 96
    assert len(seeds) == 6144 * g
print("PASS 64 batches, distinct rollout seeds, 96x1 and 96x16")

fixed = {k: torch.randn_like(p) for k, p in weights(m).items()}
copy = deepcopy(m)
copy.load_state_dict(fixed)
before = deepcopy(m.state_dict())
with fixed_teacher(m, fixed):
    assert not m.training
    preds = teacher_step(m, features, 2)
    refs = torch.cat([teacher_step(copy, tensors([x], "cpu"), 1) for x in jobs])
    torch.testing.assert_close(preds, refs)
    assert not preds.requires_grad
assert m.training and all(torch.equal(m.state_dict()[k], v) for k, v in before.items())
try:
    with fixed_teacher(m, fixed):
        raise ValueError("intentional")
except ValueError:
    pass
assert all(torch.equal(m.state_dict()[k], v) for k, v in before.items())
print("PASS teacher alignment, frozen targets, student restore including exceptions")

with tempfile.TemporaryDirectory() as tmp:
    optimizer = torch.optim.AdamW(m.parameters(), lr=3e-5, betas=(0.9, 0.95), weight_decay=0)
    optimizer.step()
    save(m, optimizer, Path(tmp), dict(step=8), signature())
    other = deepcopy(m)
    opt2 = torch.optim.AdamW(other.parameters(), lr=0.1)
    with torch.no_grad():
        for p in other.parameters():
            p.zero_()
    restore(other, opt2, Path(tmp) / "step-8", 8, signature())
    for p, q in zip(m.parameters(), other.parameters(), strict=True):
        q.grad = p.grad.clone()
    optimizer.step()
    opt2.step()
    for p, q in zip(m.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(p, q, rtol=0, atol=0)
print("PASS exact next AdamW update after synthetic checkpoint round trip")
from recipe import BASE, TEACHER
from transformers import AutoModelForCausalLM, AutoConfig
from local_ct.train import adapter
from safetensors import safe_open

cfg = AutoConfig.from_pretrained(BASE, local_files_only=True)
with torch.device("meta"):
    net = adapter(
        AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16, attn_implementation="eager"),
        None,
    )
params = weights(net)
with safe_open(TEACHER / "adapter_model.safetensors", framework="pt", device="cpu") as f:
    assert set(params) == set(f.keys())
    assert all(list(v.shape) == f.get_slice(k).get_shape() for k, v in params.items())
print("PASS all 290 LoRA tensor shapes")
import check_experts  # noqa: F401 — executes the CPU adapter comparison
from vllm import SamplingParams
from vllm.engine.arg_utils import EngineArgs

opts = options(config())
a = EngineArgs(model=os.environ["CT_MODEL"], max_model_len=10240, **opts)
assert a.max_num_seqs == config()["seqs"]
SamplingParams(
    temperature=1.0,
    top_p=1.0,
    top_k=-1,
    max_tokens=8192,
    stop_token_ids=data[0]["stops"],
    ignore_eos=True,
    detokenize=False,
)
print("PASS CPU checks", config(), signature())
