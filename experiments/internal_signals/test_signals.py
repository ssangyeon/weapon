"""Offline checks using tiny random GPT-OSS weights. No Hub or GPU."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import GptOssConfig, GptOssForCausalLM

from analysis import AXES, cosine, paired, report, save
from extract import Adapters, capture
from inventory import selection

torch.set_num_threads(1)


def tiny():
    config = GptOssConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_local_experts=4,
        num_experts_per_tok=2,
        head_dim=8,
        layer_types=["sliding_attention", "full_attention"],
        pad_token_id=0,
    )
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    return GptOssForCausalLM(config).eval()


class Checks(unittest.TestCase):
    def test_oss(self):
        torch.manual_seed(17)
        net = tiny()
        inputs = [([1, 2, 3, 4, 5], 1, 4), ([6, 3, 8], 1, 2), ([5, 7, 8, 9], 0, 2)]
        frozen = capture(net.model, inputs, 3)
        np.testing.assert_allclose(frozen, capture(net.model, inputs, 1), atol=1e-5)
        self.assertEqual(frozen.shape, (3, 2, 2, 32))
        h = (
            net.model(input_ids=torch.tensor([inputs[0][0]]), output_hidden_states=True, use_cache=False)
            .hidden_states[1][0]
            .detach()
            .numpy()
        )
        np.testing.assert_allclose(frozen[0, 0, 0], h[-1], atol=1e-5)
        np.testing.assert_allclose(frozen[0, 1, 0], h[1:4].mean(0), atol=1e-5)
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp) / "a", Path(temp) / "b"
            donor = tiny()
            donor.load_state_dict(net.state_dict())
            cfg = LoraConfig(
                task_type="CAUSAL_LM",
                r=2,
                lora_alpha=2,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "lm_head"],
                target_parameters=["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
            )
            donor = get_peft_model(donor, cfg).eval()
            expected = []
            for path in (a, b):
                with torch.no_grad():
                    for k, p in donor.named_parameters():
                        if ".lora_B." in k:
                            p.normal_(0, 0.1)
                from safetensors.torch import save_file

                cfg.save_pretrained(path)
                params = {
                    k.replace(".default.weight", ".weight"): v.detach().contiguous()
                    for k, v in donor.named_parameters()
                    if ".lora_" in k
                }
                save_file(params, path / "adapter_model.safetensors")
                expected.append(capture(donor.get_base_model().model, inputs, 3))
            live = Adapters(net, a, production=False)
            x = capture(live.decoder, inputs, 3)
            self.assertGreater(np.max(np.abs(x - frozen)), 1e-4)
            np.testing.assert_allclose(x, expected[0], atol=1e-6)
            live.load(b)
            y = capture(live.decoder, inputs, 3)
            np.testing.assert_allclose(y, expected[1], atol=1e-6)
            self.assertGreater(np.max(np.abs(x - y)), 1e-4)
            live.load(a)
            np.testing.assert_array_equal(x, capture(live.decoder, inputs, 3))

    def test_inventory(self):
        self.assertEqual(len(selection("if", "all")), 24)
        self.assertEqual(len(selection("all", "all")), 107)
        with self.assertRaises(ValueError):
            selection("character", "64")

    def test_contrasts(self):
        from inputs import contrasts

        class Text:
            def render(self, text):
                return text

        cases = contrasts(Text())
        for axis in AXES:
            self.assertEqual(len(cases[axis, "fit"]), 12)
            self.assertEqual(len(cases[axis, "test"]), 8)
            for ab, ac, ba, bc in cases[axis, "fit"]:
                self.assertEqual(ab.replace("selected option A.", "selected option B."), ac)
                self.assertEqual(ba.replace("selected option B.", "selected option A."), bc)
                self.assertEqual(ab.splitlines()[1][3:], ba.splitlines()[2][3:])

    def test_cached_cli(self):
        import contextlib
        import io
        from unittest.mock import patch

        import run
        from inventory import duplicates

        self.assertEqual(duplicates()[("hints", 32)], "hints-40")
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            args = [
                "--base",
                d,
                "--out",
                d,
                "--runs",
                "if",
                "--steps",
                "64",
                "--no-plots",
                "--bootstrap",
                "12",
            ]

            def simulate(a, items, cache, signature):
                run.record(cache / "signature.json", signature, immutable=True)
                rng = np.random.default_rng(4)
                shape = (5, 2, 3, 8)
                ref = {
                    axis + "_" + split: rng.normal(size=shape)
                    for axis in AXES
                    for split in ("fit", "test")
                }
                save(cache / "reference.npz", base=rng.normal(size=shape), **ref)
                for item in items:
                    save(cache / (item["name"] + "-64.npz"), delta=rng.normal(size=shape))

            with (
                patch.object(run, "Harmony"),
                patch.object(run, "validation", return_value=[]),
                patch.object(run, "contrasts", return_value={}),
                patch.object(run, "extract", side_effect=simulate),
            ):
                run.main(args)
            target = Path(d) / "reports" / "if_64" / "projections.csv"
            result = target.read_bytes()
            run.main(args + ["--report-only"])
            self.assertEqual(result, target.read_bytes())
            with self.assertRaises(ValueError):
                run.main(args + ["--report-only", "--steps", "56"])
            with self.assertRaises(ValueError):
                run.main(args + ["--report-only", "--contrasts", str(target)])

    def test_results(self):
        import csv

        rng = np.random.default_rng(0)
        base = rng.normal(size=(8, 2, 3, 6)).astype("f")
        choices = np.array([[3, 1, 4, 2], [1, 2, 3, 4]], dtype=float)
        np.testing.assert_array_equal(paired(choices), [2, -1])
        self.assertTrue(np.isnan(cosine(np.zeros(4), np.ones(4))))
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            vectors = np.stack([np.broadcast_to(e, base.shape[1:]) for e in np.eye(6, dtype="f")[:3]])
            probes = {
                a + "_" + s: np.tile(v[None], (5, 1, 1, 1))
                for a, v in zip(AXES, vectors)
                for s in ["fit", "test"]
            }
            save(p / "reference.npz", base=base, **probes)
            keys = []
            for k in ("if_42", "if_1042", "if_rerun", "math_42"):
                for t in (8, 16):
                    keys.append((k, t))
                    delta = np.broadcast_to(vectors[0] * (t if k != "math_42" else -t), base.shape)
                    save(p / f"{k}-{t}.npz", delta=delta)
            report(p, p, keys, bootstrap=100)
            with (p / "projections.csv").open() as fp:
                rows = list(csv.DictReader(fp))
            for r in rows:
                value = int(r["step"]) if r["direction"] == "harm" else 0
                if r["run"] == "math_42":
                    value = -value
                self.assertEqual(float(r["change"]), value)
                self.assertEqual(float(r["ci_high"]), value)
            self.assertTrue(any(r["run"] == "if_mean" for r in rows))
            with (p / "if_alignment.csv").open() as f:
                alignment = list(csv.DictReader(f))
            self.assertTrue(alignment)
            for row in alignment:
                other = row["run"] == "math_42"
                self.assertEqual(int(row["if_reference_runs"]), 3 if other else 2)
                self.assertEqual(float(row["cosine"]), -1 if other else 1)
            self.assertTrue((p / "assistant.pdf").stat().st_size > 1000)


if __name__ == "__main__":
    unittest.main()
