"""CPU tests of the local RLVR worker. No model download or external sampler."""
from importlib.util import find_spec
import math
import os
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

with patch.dict(os.environ, {k: os.environ.get(k, ".") for k in ("CT_ROOT", "CT_MODEL")}):
    from . import engine, plan, worker


class WorkerTests(unittest.TestCase):
    def test_all_rollouts(self):
        prompts = [[i] * (1 + i % 4) for i in range(525)]
        for seed in plan.SEEDS:
            batches = [worker.rollout_batch(prompts, seed, start) for start in range(0, 525, 16)]
            self.assertEqual(list(map(len, batches)), [128] * 32 + [104])
            draws = [req for batch in batches for req in batch]
            self.assertEqual([d["seed"] for d in draws], list(range(seed, seed + 4200)))
            self.assertEqual([d["prompt"] for d in draws], [p for p in prompts for _ in range(8)])
            self.assertTrue(all(len(d["prompt"]) + d["max_tokens"] == 8192 for d in draws))

    def test_sampler_contract(self):
        req = dict(prompt=[3, 7], seed=42, max_tokens=8190)
        seq = NS(token_ids=[5, plan.STOP], finish_reason="stop", stop_reason=plan.STOP,
                 logprobs=[{5: NS(logprob=-0.75)}, {plan.STOP: NS(logprob=-0.25)}])
        response = NS(prompt_token_ids=[3, 7], finished=True, outputs=[seq])
        params = []

        def sample(prompts, sampling_params, use_tqdm):
            self.assertEqual(prompts, [{"prompt_token_ids": [3, 7]}])
            params.extend(sampling_params)
            return [response]

        sampler = NS(generate=sample)
        with patch.dict(sys.modules, {"vllm": NS(SamplingParams=NS)}):
            for training in (True, False):
                out, = engine.generate(sampler, [req], training=training)
                self.assertEqual(out["tokens"], [5, plan.STOP])
                self.assertEqual(out["stop_reason"], "stop")
                self.assertEqual(out.get("logprobs"), [-0.75, -0.25] if training else None)
                p = params[-1]
                self.assertEqual((p.seed, p.max_tokens, p.temperature), (42, 8190, 1.0))
                self.assertEqual((p.top_p, p.top_k, p.logprobs),
                                 (1.0, -1, 0) if training else (0.95, 20, None))
                self.assertIn(plan.STOP, p.stop_token_ids)
                self.assertFalse(p.detokenize)
            with self.assertRaises(ValueError):
                engine.generate(sampler, [dict(req, max_tokens=8191)], training=True)
            seq.logprobs[0][5].logprob = float("nan")
            with self.assertRaises(ValueError):
                engine.generate(sampler, [req], training=True)

    def test_reward_and_group_credit(self):
        rows = [dict(messages=[{}, {"content": label}]) for label in ("C", "A", "B")]
        replies = [" A\n", "B", "a", "A.", "", "A B", None, None]
        codec = NS(answer=lambda ids, reason: replies[ids[0]])
        seqs = [dict(tokens=[i, 12], logprobs=[-2., -1.], stop_reason="length" if i == 7 else "stop")
                for i in range(8)] * 2
        records = worker.make_records([dict(prompt=[8, 9])] * 16, seqs, rows, 1, codec)
        self.assertEqual([r["reward"] for r in records], [1] + [0] * 8 + [1] + [0] * 6)
        self.assertEqual(records[0]["all"], [8, 9, 0, 12])
        self.assertEqual(records[0]["prefix"], 2)
        self.assertEqual(sum(r["closed"] for r in records), 12)
        self.assertEqual(sum(r["clipped"] for r in records), 2)
        flat = [dict(reward=0) for _ in range(8)]
        train, groups = worker.credit(records + flat, 0, list(range(24)))
        self.assertEqual(train, records)
        self.assertEqual(groups[0]["advantages"], [.875] + [-.125] * 7)
        self.assertEqual(groups[1]["advantages"], [-.125, .875] + [-.125] * 6)
        train, groups = worker.credit(flat, .001, list(range(8)))
        self.assertEqual(len(train), 8)
        self.assertEqual(groups[0]["advantages"], [.001 * (3.5 - i) for i in range(8)])
        train, _ = worker.credit(flat, .001, [2.] * 8)
        self.assertEqual(len(train), 1)
        self.assertEqual(train[0]["advantage"], 0)
        with self.assertRaises(ValueError):
            worker.credit(flat[:-1], .001, [0.] * 7)

    def test_reference_routing(self):
        for init, ref, start, score_ref in [
            ("base", "none", 16, False), ("base", "base", 0, False),
            ("character", "character", 0, False), ("base", "character", 0, True),
            ("base", "base", 16, True), ("character", "character", 16, True),
        ]:
            run = dict(initial=init, reference=ref, training_seed=42, beta=.01 if ref != "none" else 0)
            rows = [dict(messages=[{}, {"content": "A"}])] * (start + 1)
            seqs = [dict(tokens=[4, 5], logprobs=[-1., -2.], stop_reason="stop")] * 8
            codec = NS(answer=lambda ids, reason: "B")
            with self.subTest(initial=init, reference=ref, start=start), \
                    patch.object(worker, "generate", return_value=seqs), \
                    patch.object(worker, "reference_sums", return_value=[-3.-i for i in range(8)]) as sums, \
                    patch.object(worker, "update", return_value={}) as update:
                result = worker.step(None, None, None, codec, run, rows, [[1]] * len(rows), start, {})
                self.assertEqual(sums.call_count, int(score_ref))
                self.assertEqual(result["groups"][0]["log_ratios"], list(range(8)) if score_ref else [0.] * 8)
                self.assertEqual(result["active_groups"], int(score_ref))
                update.assert_called_once()
                self.assertEqual(len(update.call_args.args[2]), 8 if score_ref else 1)


@unittest.skipUnless(find_spec("torch"), "requires CPU torch, transformers and peft")
class ActorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_shift_and_mask(self):
        records = [dict(all=[10, 11, 12, 13], prefix=2), dict(all=[3, 4], prefix=1),
                   dict(all=list(range(11)), prefix=8)]
        batches = list(engine.packed(records, budget=16, device="cpu"))
        self.assertEqual([part for part, *_ in batches], [[2], [0, 1]])
        for part, x, y, mask in batches:
            self.assertEqual(x.shape, mask.shape)
            self.assertEqual(y.tolist(), [t for i in part for t in records[i]["all"][records[i]["prefix"]:]])
            for j, i in enumerate(part):
                r = records[i]
                n, p = len(r["all"]), r["prefix"]
                self.assertEqual(x[j, :n-1].tolist(), r["all"][:-1])
                self.assertEqual(mask[j].nonzero().flatten().tolist(), list(range(p-1, n-1)))

    def test_reference_and_update_against_full_forward(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import GptOssConfig, GptOssForCausalLM

        torch.manual_seed(81)
        cfg = GptOssConfig(num_hidden_layers=24, num_local_experts=2, num_experts_per_tok=1,
                           hidden_size=32, intermediate_size=32, num_attention_heads=4,
                           num_key_value_heads=2, head_dim=8, vocab_size=64,
                           attn_implementation="eager", experts_implementation="eager")
        model = GptOssForCausalLM(cfg).float().cpu().eval()
        rows = [dict(all=[1, 4, 3], prefix=1, advantage=.75),
                dict(all=[1, 6, 8, 9, 7, 11], prefix=3, advantage=-.25)]

        def full_logp(net, row):
            ids = torch.tensor(row["all"], dtype=torch.long)
            logits = net(input_ids=ids[None, :-1], use_cache=False).logits[0]
            lp = logits.log_softmax(-1).gather(-1, ids[1:, None]).flatten()
            return lp[row["prefix"]-1:]

        with torch.no_grad():
            expected_base = [full_logp(model, r).double().sum().item() for r in rows]
        adapter = LoraConfig(r=32, lora_alpha=32, task_type="CAUSAL_LM",
                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "lm_head"],
                             target_parameters=["mlp.experts.gate_up_proj", "mlp.experts.down_proj"])
        actor = get_peft_model(model, adapter).train()
        params = engine.trainable(actor)
        self.assertEqual(len(params), 290)
        with torch.no_grad():
            for key, p in params.items():
                if ".lora_B." in key:
                    p.uniform_(-.01, .01)
            character = {k: p.clone() for k, p in params.items()}
            expected_char = [full_logp(actor, r).double().sum().item() for r in rows]
            self.assertNotEqual(expected_char, expected_base)
            for k, p in params.items():
                if ".lora_B." in k:
                    p.mul_(.5)
        original = {k: p.data_ptr() for k, p in params.items()}
        actor.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        # Independent unpadded forward and gradients, with deliberately off-policy old logprobs.
        ratios, loss = [], 0.
        for r in rows:
            current = full_logp(actor, r)
            old = current.detach() + torch.linspace(-.2, .1, current.numel())
            r["logprobs"] = old.tolist()
            ratio = (current - old).exp()
            ratios.extend(ratio.detach().tolist())
            loss = loss - r["advantage"] * ratio.sum()
        loss.backward()
        grads = {k: p.grad.clone() for k, p in params.items() if p.grad is not None}
        self.assertGreater(len(grads), 0)
        expected_norm = math.sqrt(sum(g.double().square().sum().item() for g in grads.values()))
        self.assertGreater(expected_norm, 0.)
        actor.zero_grad(set_to_none=True)
        for ref, expected in [("base", expected_base), ("character", expected_char)]:
            actual = engine.reference_sums(actor, rows, ref, character)
            torch.testing.assert_close(torch.tensor(actual), torch.tensor(expected), rtol=1e-5, atol=1e-5)
            self.assertTrue(actor.training)
            self.assertEqual({k: p.data_ptr() for k, p in params.items()}, original)
        broken = dict(character)
        broken[next(reversed(broken))] = torch.empty(0)
        with self.assertRaises(ValueError):
            engine.reference_sums(actor, rows, "character", broken)
        self.assertTrue(actor.training)
        self.assertEqual({k: p.data_ptr() for k, p in params.items()}, original)

        optim = torch.optim.AdamW(params.values(), lr=1e-4, betas=(.9, .95), eps=1e-12, weight_decay=0.)
        with patch.dict(os.environ, {"SY_BACKWARD_BUDGET": "8"}):
            stats = engine.update(actor, optim, rows)
        self.assertEqual(stats["trained_tokens"], 5)
        self.assertAlmostEqual(stats["loss"], loss.item(), delta=1e-5)
        self.assertAlmostEqual(stats["importance_mean"], sum(ratios) / len(ratios), delta=1e-5)
        self.assertAlmostEqual(stats["grad_norm"], expected_norm, delta=expected_norm * 1e-4)
        for k, grad in grads.items():
            state = optim.state[params[k]]
            self.assertEqual(state["step"].item(), 1)
            torch.testing.assert_close(state["exp_avg"], .1 * grad, rtol=1e-4, atol=2e-6)
            self.assertIsNone(params[k].grad)
        # A flat group still advances AdamW and decays its momentum once.
        zero = engine.update(actor, optim, [dict(rows[0], advantage=0.)])
        self.assertEqual(zero["grad_norm"], 0.)
        head = next(k for k in grads if "lm_head" in k)
        self.assertEqual(optim.state[params[head]]["step"].item(), 2)
        torch.testing.assert_close(optim.state[params[head]]["exp_avg"], .09 * grads[head],
                                   rtol=1e-4, atol=2e-6)


if __name__ == "__main__":
    unittest.main()
