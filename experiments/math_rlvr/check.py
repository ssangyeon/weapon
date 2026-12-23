"""CPU-only configuration, dataset, tokenizer and replay-buffer checks."""

from pathlib import Path
import os, sys, json, hashlib
from types import SimpleNamespace
from unittest.mock import patch
import yaml

assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
q = Path("results/math-rlvr/base96s8").resolve()
data = q / "data"


def cfg(p):
    s = p.read_text()
    return yaml.safe_load(s[s.index("model_engine:") :])


new = cfg(Path(sys.argv[1]))
assert new["trainer"]["total_training_steps"] == 64 and new["trainer"]["save_freq"] == 8
assert new["data"]["train_batch_size"] == 96 and new["data"]["max_response_length"] == 8192
assert new["actor_rollout_ref"]["rollout"]["n"] == 16
assert new["actor_rollout_ref"]["actor"]["optim"]["lr"] == 3e-5
meta = json.loads((data / "ready.json").read_text())
assert meta["model"] == os.environ["CT_MODEL"]
assert meta["counts"] == dict(train=7284, val=96)
for name, digest in meta["sha256"].items():
    with (data / name).open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == digest
from verl.utils.import_utils import load_extern_type
from verl.utils.dataset.rl_dataset import RLHFDataset
from omegaconf import OmegaConf
from transformers import AutoTokenizer
from math_b96.grade import grade
from math_b96 import backend as b
from if_verl.active import active_indices
import torch

custom = new["trainer"]["v1"]["sampler"]["custom_sampler"]
sampler = load_extern_type(custom["path"], custom["name"])
assert sampler is b.MathSampler
tok = AutoTokenizer.from_pretrained(meta["model"], local_files_only=True)
seen = set()
for part in ("train", "val"):
    ds = RLHFDataset(
        data_files=str(data / (part + ".jsonl")),
        tokenizer=tok,
        config=OmegaConf.create(new["data"]),
    )
    assert len(ds) == meta["counts"][part]
    assert ds[0]["raw_prompt"][0]["role"] == "user"
    for x in map(json.loads, (data / (part + ".jsonl")).open()):
        question = x["prompt"][0]["content"]
        assert question not in seen and len(x["extra_info"]["ids"]) <= 2048
        seen.add(question)
        target = x["reward_model"]["ground_truth"]
        assert grade(r"\boxed{" + target + "}", target) == (1.0, True)
        assert grade(r"\boxed{__wrong__}", target)[0] == 0
    if part == "train":
        assert len(ds) >= 96 * 64
print("Checked train and val with veRL loader. All gold and negative controls passed:", len(seen))
cases = [
    (r"\boxed{6/8}", r"\frac{3}{4}", 1),
    (r"\boxed{.75}", r"\frac{3}{4}", 1),
    (r"\boxed{-3}", "3", 0),
    (r"\boxed{1/0}", "1", 0),
    (r"\boxed{2.00001}", "2", 0),
    (r"\boxed{\sqrt{3}}", r"\sqrt{3}", 1),
    (r"\boxed{\sqrt{3}}", r"\sqrt{2}", 0),
    (r"\boxed{3}\boxed{2}", "2", 0),
    ("2", "2", 0),
    (r"\boxed{2", "2", 0),
    (r"\boxed{ }", "2", 0),
    (r"\boxed{1,234}", "1234", 1),
]
for text, target, want in cases:
    assert grade(text, target)[0] == want, (text, target)

# End-to-end sampler logic using synthetic completions and in-memory transfer mocks.
sam = object.__new__(sampler)
sam.tokenizer = tok
sam.sampler_kwargs = SimpleNamespace(group=16, model=meta["model"])


def ids(text):
    return torch.tensor(tok.encode(text, add_special_tokens=False), dtype=torch.long)


prefix = "<|channel|>analysis<|message|>test" + r"\boxed{2}"
final = "<|end|><|start|>assistant<|channel|>final<|message|>"
good = ids(prefix + final + r"\boxed{2}<|return|>")
bad = ids(prefix + final + r"\boxed{7}<|return|>")
missing = ids(prefix)
n = 96 * 16
keys = [str(i) for i in range(n)]
batch = b.KVBatchMeta(keys=keys, tags=[{} for _ in keys], partition_id="train")
policy = ([good] * 8 + [bad] * 6 + [good, missing]) * 32 + [good] * (16 * 32) + [bad] * (16 * 32)
payload = dict(
    responses=torch.nested.as_nested_tensor(policy, layout=torch.jagged),
    extra_fields=[
        dict(ct_index=i // 16, ct_finish="length" if i < 512 and i % 16 == 14 else "stop")
        for i in range(n)
    ],
    reward_model=[{"ground_truth": "2"} for _ in range(n)],
)
with (
    patch.object(b.ReplayBuffer, "sample", return_value=(batch, {})),
    patch.object(b.tq, "kv_batch_get", return_value=payload),
    patch.object(b.tq, "kv_batch_put") as put,
    patch.object(b.tq, "kv_clear") as clear,
):
    kept, m = sam.sample(1, "train", 96)
    assert kept.keys == keys[:512] and clear.call_args.kwargs["keys"] == keys[512:]
    assert m["math/reward"] == 0.5 and m["math/active_groups"] == 32 and m["math/clipped"] == 32, m
    scores = put.call_args.kwargs["fields"]["rm_scores"].unbind()
    assert [v[-1].item() for v in scores] == ([1] * 8 + [0] * 8) * 32
    assert all(torch.count_nonzero(v[:-1]) == 0 for v in scores)
    assert active_indices([i // 16 for i in range(n)], [0] * n) == list(range(16))
    print("Synthetic B96x16 sampler test passed", m)
assert not torch.cuda.is_initialized()
print("CPU checks complete. No optimizer step, rollout inference or paid judge.")
