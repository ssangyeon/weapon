"""CPU-only preflight in the actual B200 Python environment, using tiny random weights."""

import math
import os
import unittest

from core import STOP, Episode, need, validate


def check():
    need(os.environ["CUDA_VISIBLE_DEVICES"] == "")
    import actor
    import torch
    from test_sync import SyncTest
    from transformers import GptOssConfig, GptOssForCausalLM
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    from local_ct.publish import expected_keys
    from local_ct.train import adapter

    torch.set_num_threads(1)
    need(torch.cuda.device_count() == 0)
    SamplingParams(
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        logprobs=0,
        seed=42,
        max_tokens=8192,
        ignore_eos=True,
        stop_token_ids=list(STOP),
        detokenize=False,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    need(
        unittest.TextTestRunner(verbosity=1)
        .run(unittest.defaultTestLoader.loadTestsFromTestCase(SyncTest))
        .wasSuccessful()
    )
    torch.manual_seed(81)
    model = GptOssForCausalLM(
        GptOssConfig(
            num_hidden_layers=24,
            num_local_experts=2,
            num_experts_per_tok=1,
            hidden_size=32,
            intermediate_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            vocab_size=200064,
            attn_implementation="eager",
            experts_implementation="eager",
        )
    )
    net = adapter(model, None).float()
    params = actor.weights(net)
    need(params.keys() == expected_keys())
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    net.train()
    for n, p in params.items():
        if "lora_B" in n:
            torch.nn.init.uniform_(p, -0.01, 0.01)
    net.zero_grad(set_to_none=True)
    a = actor.advantages([1, 0, 0, 0, 0, 0, 0, 0])
    need(a == [0.875] + [-0.125] * 7 and actor.advantages([1] * 8) == [0.0] * 8)
    tape = Episode()
    tape.observe([11, 12, 13], 0)
    tape.act([14, STOP[1]], [-12.3, -12.1])
    tape.observe([15, 16, 17], 1)
    tape.act([18, 19, STOP[0]], [-11.8, -12.21, -12.35])
    row = tape.row()
    need(validate(row) == 5)
    ix = torch.tensor([2, 3, 7, 8, 9])
    x = torch.tensor(row["ids"])
    logits = net(input_ids=x[:-1][None, :], use_cache=False).logits[0, ix]
    lp = logits.log_softmax(-1).gather(-1, x[ix + 1, None]).flatten()
    old = torch.tensor(row["old"])
    ref = -(a[0] * (lp - old).exp()).mean()
    ref.backward()
    grads = {k: p.grad.clone() for k, p in params.items()}
    net.zero_grad(set_to_none=True)
    stats = actor.backward(net, row, a[0], 5, torch.device("cpu"), chunk=2)
    need(all(map(math.isfinite, stats.tolist())))
    for k, p in params.items():
        torch.testing.assert_close(p.grad, grads[k], rtol=1e-4, atol=3e-6)
    for proj in ("lm_head", "attn", "experts"):
        need(any(p.grad.abs().max().item() > 0 for k, p in params.items() if proj in k), proj)
    print(
        "CPU pass: 290 PEFT gradients vs unchunked objective; action-only mask; 2 sync tests; verl, vLLM parameters."
    )
