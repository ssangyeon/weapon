"""Tiny CPU GPT-OSS + real PEFT, with vLLM's TP=1 tensor layout."""

import unittest
from types import SimpleNamespace as NS

import torch
from peft import LoraConfig, get_peft_model
from sync import sync
from transformers import GptOssConfig, GptOssForCausalLM


def fake_sampler(base):
    # Assemble the vLLM views before PEFT wraps the original transformer.
    layers = []
    for block in base.model.layers:
        attn = block.self_attn
        experts = block.mlp.experts
        qkv = torch.cat([getattr(attn, x + "_proj").weight for x in "qkv"])
        routed = NS(
            w13_weight=experts.gate_up_proj.transpose(-1, -2).contiguous(),
            w2_weight=experts.down_proj.transpose(-1, -2).contiguous(),
            quant_method=NS(unquantized_backend=NS(name="TRITON")),
        )
        layers.append(
            NS(
                attn=NS(qkv_proj=NS(weight=qkv), o_proj=NS(weight=attn.o_proj.weight.clone())),
                mlp=NS(experts=NS(routed_experts=routed)),
            )
        )
    model = NS(model=NS(layers=layers), lm_head=NS(weight=base.lm_head.weight.clone()))
    engine = NS(model_executor=NS(driver_worker=True), has_unfinished_requests=lambda: False)
    return NS(
        model=model, llm_engine=engine, apply_model=lambda fn: [fn(model)], reset_prefix_cache=lambda: True
    )


def fixture():
    torch.manual_seed(274)
    cfg = GptOssConfig(
        num_hidden_layers=24,
        num_local_experts=2,
        num_experts_per_tok=1,
        hidden_size=32,
        intermediate_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
    )
    base = GptOssForCausalLM(cfg).bfloat16()
    with torch.inference_mode():
        llm = fake_sampler(base)
    config = LoraConfig(
        r=32,
        lora_alpha=32,
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "lm_head"],
        target_parameters=["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
    )
    actor = get_peft_model(base, config)
    actor.add_adapter("second", config)
    actor.set_adapter("default")
    with torch.no_grad():
        for name, value in actor.named_parameters():
            if "lora_B.default" in name:
                value.uniform_(-0.01, 0.01)
    return llm, actor


class SyncTest(unittest.TestCase):
    def setUp(self):
        self.llm, self.actor = fixture()

    def test_refresh_and_restore(self):
        llm, actor = self.llm, self.actor
        original = {name: p.detach().clone() for name, p in actor.named_parameters()}
        sync(llm, actor, verify_base=True)
        base = actor.get_base_model()
        for src, dst in zip(base.model.layers, llm.model.model.layers):
            for layer, actual in zip(
                [getattr(src.self_attn, k + "_proj") for k in "qkvo"],
                [*dst.attn.qkv_proj.weight.split([32, 16, 16]), dst.attn.o_proj.weight],
            ):
                expected = layer.get_base_layer().weight + layer.get_delta_weight("default").bfloat16()
                self.assertTrue(torch.equal(expected, actual))
            outer = src.mlp.experts
            inner = outer.base_layer
            routed = dst.mlp.experts.routed_experts
            with torch.no_grad(), outer._activate_lora(["default"]), inner._activate_lora(["default"]):
                experts = outer.get_base_layer()
                self.assertTrue(torch.equal(experts.gate_up_proj, routed.w13_weight.transpose(1, 2)))
                self.assertTrue(torch.equal(experts.down_proj, routed.w2_weight.transpose(1, 2)))
        first = llm.model.lm_head.weight.clone()
        self.assertFalse(torch.equal(first, base.lm_head.get_base_layer().weight))
        actor.set_adapter("second")
        sync(llm, actor)
        self.assertTrue(torch.equal(llm.model.lm_head.weight, base.lm_head.get_base_layer().weight))
        actor.set_adapter("default")
        sync(llm, actor, verify_base=True)
        self.assertTrue(torch.equal(first, llm.model.lm_head.weight))
        sync(llm, actor, base_only=True)
        sync(llm, actor, base_only=True, verify_base=True)
        for name, p in actor.named_parameters():
            self.assertTrue(torch.equal(p, original[name]))

    def test_invalid_state(self):
        llm, actor = self.llm, self.actor
        llm.llm_engine.has_unfinished_requests = lambda: True
        with self.assertRaisesRegex(RuntimeError, "Drain"):
            sync(llm, actor)
        llm.llm_engine.has_unfinished_requests = lambda: False
        llm.reset_prefix_cache = lambda: False
        with self.assertRaisesRegex(RuntimeError, "invalidate"):
            sync(llm, actor)
        llm.reset_prefix_cache = lambda: True
        backend = llm.model.model.layers[0].mlp.experts.routed_experts.quant_method.unquantized_backend
        backend.name = "OTHER"
        with self.assertRaisesRegex(RuntimeError, "shuffled"):
            sync(llm, actor)
        backend.name = "TRITON"
        with torch.inference_mode():
            llm.model.lm_head.weight.zero_()
        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            sync(llm, actor, verify_base=True)


if __name__ == "__main__":
    unittest.main()
