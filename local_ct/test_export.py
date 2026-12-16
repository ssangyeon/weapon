"""Synthetic CPU-only tests. Run python -m unittest local_ct.test_export."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from safetensors.torch import load_file, save_file

if __package__:
    from .export import export
else:
    from export import export


A = "base_model.model.model.layers.0.mlp.experts.base_layer.lora_A.weight"
B = "base_model.model.model.layers.0.mlp.experts.lora_B.weight"
C = "base_model.model.lm_head.lora_A.weight"


class ExportTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.actor, self.ref, self.out = root / "actor", root / "sft", root / "out"
        self.actor.mkdir()
        self.ref.mkdir()
        (self.ref / "adapter_config.json").write_text(json.dumps(dict(peft_type="LORA", r=2, lora_alpha=2)))
        self.full = {A: torch.arange(22.).reshape(2, 11), B: torch.arange(16.).reshape(8, 2), C: torch.eye(2)}
        save_file({k: torch.zeros_like(t) for k, t in self.full.items()}, str(self.ref / "adapter_model.safetensors"))
        (self.actor / "fsdp_config.json").write_text('{"world_size": 4}')

    def shards(self, mutate=None):
        order = [1, 2, 0, 3]
        for rank in range(4):
            # Explicit rank metadata for CPU fixtures, no torch process group.
            with patch("torch.distributed.device_mesh.get_rank", return_value=rank):
                mesh = DeviceMesh("cpu", order, mesh_dim_names=("fsdp",), _init_backend=False)
            state = {}
            for key, placement in [(A, Shard(1)), (B, Shard(0)), (C, Replicate())]:
                full = self.full[key]
                part = (full.chunk(4, dim=placement.dim)[order.index(rank)]
                        if isinstance(placement, Shard) else full)
                shard = DTensor.from_local(part.contiguous().clone(), device_mesh=mesh, placements=(placement,),
                                           run_check=False, shape=full.shape, stride=full.stride())
                state[key.replace(".weight", ".default.weight")] = shard
            if mutate:
                mutate(rank, state)
            torch.save(state, self.actor / f"model_world_size_4_rank_{rank}.pt")

    def run_export(self):
        return export(self.actor, self.ref, self.out)

    def test_four_ranks_dtensor_roundtrip(self):
        self.shards()
        result = self.run_export()
        self.assertEqual(result["tensors"], 3)
        got = load_file(str(self.out / "adapter_model.safetensors"))
        for k, v in self.full.items():
            torch.testing.assert_close(got[k], v, rtol=0, atol=0)
        self.assertEqual((self.ref / "adapter_config.json").read_bytes(),
                         (self.out / "adapter_config.json").read_bytes())
        with self.assertRaises(FileExistsError):
            self.run_export()

    def test_missing_rank(self):
        self.shards()
        (self.actor / "model_world_size_4_rank_1.pt").unlink()
        with self.assertRaisesRegex(ValueError, "Missing rank"):
            self.run_export()

    def test_missing_key(self):
        self.shards(lambda r, s: s.popitem() if r == 2 else None)
        with self.assertRaisesRegex(ValueError, "Missing"):
            self.run_export()

    def test_unexpected_tensor(self):
        self.shards(lambda r, s: s.update({"base_model.lm_head.weight": torch.ones(1)}))
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            self.run_export()

    def test_nonfinite_rejected(self):
        self.full[B][2, 1] = float("nan")
        self.shards()
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.run_export()
        self.assertFalse(self.out.exists())

    def test_plain_replicas_must_match(self):
        self.shards(lambda r, s: s.update({C.replace(".weight", ".default.weight"): torch.eye(2) * r}))
        with self.assertRaisesRegex(ValueError, "replicated tensors differ"):
            self.run_export()

    def test_wrong_shape_rejected(self):
        self.full[B] = torch.ones(8, 3)
        self.shards()
        with self.assertRaisesRegex(ValueError, "shape"):
            self.run_export()


if __name__ == "__main__":
    unittest.main()
