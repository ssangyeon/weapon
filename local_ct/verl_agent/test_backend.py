"""Offline CPU check with real veRL schema, artificial generation, and injected verdicts."""
import asyncio
import json
import math
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import torch
from omegaconf import OmegaConf
from verl.workers.rollout.replica import TokenOutput

from local_ct.test_reward_bridge import ToyTokenizer
from local_ct.verl_agent.ct_backend import ConstitutionSampler, HarmonyLoop, KVBatchMeta, ReplayBuffer, tq
from local_ct.verl_agent.ct_loss import ct_importance


def main():
    loop = object.__new__(HarmonyLoop)
    loop.rollout_config = SimpleNamespace(response_length=512)
    tokens = list(b"analysisworkassistantfinalanswer")
    generated = TokenOutput(token_ids=tokens, log_probs=[-.5] * len(tokens), stop_reason="completed")
    loop.server_manager = SimpleNamespace(generate=AsyncMock(return_value=generated))
    extra = dict(ids=[11, 22, 33], index=0, round=0, stops=[101])
    out = asyncio.run(loop.run(dict(temperature=1.), extra_info=extra))
    call = loop.server_manager.generate.call_args.kwargs
    assert call["prompt_ids"] == extra["ids"] and call["sampling_params"]["stop_token_ids"] == [101]
    record = out.as_dict()
    assert record["responses"].tolist() == tokens and record["rollout_log_probs"].numel() == len(tokens)
    model = dict(ground_truth=json.dumps(dict(question="How?", id="chat:1", source="chat")))
    data = dict(responses=torch.stack([record["responses"]] * 2),
                extra_fields=[record["extra_fields"]] * 2,
                reward_model=SimpleNamespace(tolist=lambda: [model] * 2))
    sampler = object.__new__(ConstitutionSampler)
    sampler.tokenizer = ToyTokenizer()
    meta = KVBatchMeta(partition_id="train", keys=["uid_1_0", "uid_0_0"], tags=[{}, {}])
    with TemporaryDirectory(dir=".") as root:
        sampler.sampler_kwargs = OmegaConf.create(dict(smoke=True, allow_paid=False,
                                                       arm="assigned_rules", output=root, concurrency=1))
        with patch.object(ReplayBuffer, "sample", return_value=(meta, {})), \
                patch.object(tq, "kv_batch_get", return_value=data), patch.object(tq, "kv_batch_put") as put:
            batch, metrics = sampler.sample(1, "train", 1)
            assert batch.keys == ["uid_0_0", "uid_1_0"] and metrics["constitution/n_groups_trained"] == 1
            rm = put.call_args.kwargs["fields"]["rm_scores"].unbind()
            assert [x.sum().item() for x in rm] == [0., 1.]
    lp = torch.tensor([[math.log(2.), math.log(.5), 90.]], requires_grad=True)
    loss, _ = ct_importance(torch.zeros_like(lp), lp, torch.tensor([[1., -1., 1.]]),
                            torch.tensor([[1, 1, 0]]), "token-sum", SimpleNamespace(global_batch_info={}))
    loss.backward()
    torch.testing.assert_close(lp.grad, torch.tensor([[-2., .5, 0.]]))
    print("OK: prompt IDs, rollout log-probs, grouped mock rewards, unclipped loss gradient")


if __name__ == "__main__":
    main()
