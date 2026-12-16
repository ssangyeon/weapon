"""Exercise the Figure 2 Character checkpoint gate without GPU or network access."""
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import rl
from local_ct import publish


def put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


def fake_weights(names):
    table = {key: dict(shape=[1], dtype="BF16", data_offsets=[2*i, 2*i+2])
             for i, key in enumerate(names)}
    table["__metadata__"] = {"format": "pt"}
    header = json.dumps(table).encode()
    return len(header).to_bytes(8, "little") + header + bytes(2*len(names))


class TestRL(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.base = root / "base"
        self.prior = root / "sft32"
        self.out = root / "rl32"
        prompt = dict(panel="b", id="q", temperature=1.0, ids=[1, 2], max_tokens=32766, rank=0)
        self.pinned = {
            "tokenizer": put(self.base / "tokenizer.json", {}),
            "prompts.jsonl": put(self.prior / "prompts.jsonl", prompt),
            "tasks.jsonl": put(self.prior / "tasks.jsonl", dict(panel="b", id="q", temperature=1.0)),
        }
        put(self.prior / "inputs.json", dict(self.pinned, stage="sft", max_length=32768))
        sft = root / "sft/final"
        sft_sha = put(sft / "adapter_model.safetensors", b"SFT")
        attrs = patch.multiple(rl, RL=root / "rl", EXIT=root / "exit", SFT=sft,
                               SFT_SHA=sft_sha, PINNED=self.pinned, COUNTS={"b": 1})
        attrs.start()
        self.addCleanup(attrs.stop)
        env = patch.dict(os.environ, CT_MODEL=str(self.base))
        env.start()
        self.addCleanup(env.stop)

    def make_parent(self):
        final = rl.RL / "final"
        actor = rl.RL / "checkpoints/global_step_60/actor"
        config = dict(peft_type="LORA", task_type="CAUSAL_LM", r=32, lora_alpha=32, lora_dropout=0,
                      bias="none", target_modules=publish.MODULES, target_parameters=publish.PARAMETERS)
        config_sha = put(final / "adapter_config.json", config)
        put(rl.SFT / "adapter_config.json", config)
        put(self.prior / "adapter.json", dict(stage="sft", step=319, weights=rl.SFT_SHA, config=config_sha))
        digest = put(final / "adapter_model.safetensors", fake_weights(sorted(publish.expected_keys())))
        meta = dict(actor=str(actor), reference=str(rl.SFT), world_size=4, tensors=290, parameters=376346624,
                    reference_config_sha256=config_sha, adapter_sha256=digest)
        put(rl.RL / "complete.json", meta)
        put(final / "export.json", meta)
        put(rl.RL / "checkpoints/latest_checkpointed_iteration.txt", b"60")
        put(rl.EXIT, b"0")
        return digest

    def test_preflight_without_parent(self):
        put(self.prior / "metrics.jsonl", b"not reusable")
        self.assertIsNone(rl.prepare(self.out, self.prior))
        self.assertEqual({p.name for p in self.out.iterdir()}, {"tasks.jsonl", "prompts.jsonl", "inputs.json"})
        self.assertEqual(rl.read(self.out / "inputs.json"), dict(self.pinned, stage="rl", max_length=32768))
        for name in ("tasks.jsonl", "prompts.jsonl"):
            self.assertEqual((self.out / name).read_bytes(), (self.prior / name).read_bytes())
        put(self.prior / "prompts.jsonl", b"changed")
        with self.assertRaisesRegex(ValueError, "Changed prior"):
            rl.prepare(self.out, self.prior)

    def test_parent_and_replay(self):
        digest = self.make_parent()
        final, identity = rl.prepare(self.out, self.prior, digest)
        self.assertEqual(final, rl.RL / "final")
        self.assertEqual(identity["weights"], digest)
        self.assertEqual(rl.read(self.out / "adapter.json"), identity)
        self.assertEqual(rl.prepare(self.out, self.prior, digest, readonly=True), (final, identity))
        with self.assertRaisesRegex(ValueError, "requested Character"):
            rl.validate_parent("0" * 64, self.prior)
        put(self.out / "adapter.json", {})
        with self.assertRaisesRegex(ValueError, "Changed RL"):
            rl.prepare(self.out, self.prior, digest, readonly=True)

    def test_reject_wrong_lineage(self):
        digest = self.make_parent()
        for path, changed in [
            (rl.EXIT, b"1"),
            (rl.RL / "checkpoints/latest_checkpointed_iteration.txt", b"59"),
            (rl.RL / "complete.json", {}),
            (rl.RL / "final/adapter_config.json", {}),
            (rl.SFT / "adapter_model.safetensors", b"substitution"),
            (rl.RL / "final/adapter_model.safetensors", fake_weights(["wrong"])),
        ]:
            with self.subTest(file=path.name):
                original = path.read_bytes()
                put(path, changed)
                with self.assertRaises(ValueError):
                    rl.validate_parent(digest, self.prior)
                put(path, original)
        meta = rl.read(rl.RL / "complete.json")
        meta["actor"] = meta["actor"].replace("step_60", "step_59")
        put(rl.RL / "complete.json", meta)
        put(rl.RL / "final/export.json", meta)
        with self.assertRaisesRegex(ValueError, "Unexpected RL export"):
            rl.validate_parent(digest, self.prior)

    def test_reject_truncated_merge(self):
        model = self.out / "merged"
        shard = "data.safetensors"
        for folder in (model, self.base):
            put(folder / "model.safetensors.index.json", dict(weight_map={"a": shard}))
        put(model / "tokenizer.json", {})
        origin = dict(stage="rl", step=60, weights="value")
        put(model / "origin.json", origin)
        put(model / shard, fake_weights(["a"]))
        rl.verify_merge(model, origin)
        with self.assertRaisesRegex(ValueError, "provenance"):
            rl.verify_merge(model, dict(origin, step=59))
        put(model / shard, fake_weights(["a"])[:-1])
        with self.assertRaisesRegex(ValueError, "BF16 shard"):
            rl.verify_merge(model, origin)


if __name__ == "__main__":
    unittest.main()
