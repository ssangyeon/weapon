"""CPU checks on installed veRL, with no Ray session or model load."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import torch
from tensordict import TensorDict
from verl.utils import tensordict_utils as tu
from verl.utils.import_utils import load_extern_type
from verl.workers.utils.losses import ppo_loss
from verl.trainer.ppo.utils import need_reference_policy
import local_ct.verl_agent.ct_loss  # noqa: F401 - registers the actual token-sum policy objective
from pathlib import Path
DATA = Path("results/if-rlvr/base96s8/data")
from if_verl import kl_sampler as ks


def nested(rows):
    return torch.nested.as_nested_tensor([torch.tensor(row) for row in rows], layout=torch.jagged)


def run_loss(c, equal=False):
    actor = SimpleNamespace(policy_loss={"loss_mode": "ct_importance"}, global_batch_info={},
                            loss_agg_mode="token-sum", entropy_coeff=0., loss_scale_factor=None,
                            use_kl_loss=True, kl_loss_type="low_var_kl", kl_loss_coef=c)
    assert need_reference_policy(SimpleNamespace(algorithm={"use_kl_in_reward": False},
                                 actor_rollout_ref=SimpleNamespace(actor=actor)))
    data = TensorDict(dict(prompts=nested([[10, 11], [10]]), responses=nested([[12, 13], [14]]),
                      response_mask=nested([[1, 0], [1]]), advantages=nested([[0., 0.], [0.]]),
                      old_log_probs=nested([[-1., -2.], [-1.]]),
                      ref_log_prob=nested([[-1. if equal else -1.3, -1.5], [-1. if equal else -0.5]])),
                      batch_size=[2])
    tu.assign_non_tensor(data, dp_size=4, batch_num_tokens=2, global_batch_size=2)
    logp = torch.tensor([-2., -1., -2., -2., -1., -2.], requires_grad=True)
    loss, stats = ppo_loss(actor, {"log_probs": logp}, data)
    loss.backward()
    assert stats["kl_coef"] == c and "kl_loss" in stats
    assert not logp.grad[[0, 2, 3, 5]].any()
    return loss.detach(), logp.grad


def sampler_test():
    cls = load_extern_type("pkg://if_verl.kl_sampler", "KLIFSampler")
    sampler = cls.__new__(cls)
    sampler.sampler_kwargs = SimpleNamespace(group=16)
    sampler.tokenizer = SimpleNamespace(decode=lambda *args, **kwargs: "analysis ok assistantfinalHello")
    with (DATA/"train.jsonl").open() as f:
        label = json.loads(next(f))["reward_model"]
    cached_score = ks.score(sampler.tokenizer, torch.tensor([10]), label["ground_truth"])
    assert 0 <= cached_score <= 1
    n = 96 * 16
    batch = list(range(n))
    payload = dict(responses=torch.ones(n, 2, dtype=torch.long), reward_model=[label]*n,
                   extra_fields=[dict(ct_index=i//16, ct_finish="length" if i < n-1 else "stop")
                                 for i in range(n)])
    class Batch(list):
        pass
    b = Batch(batch)
    b.keys = batch
    with patch.object(ks.ReplayBuffer, "sample", return_value=(b, {})), \
         patch.object(ks.tq, "kv_batch_get", return_value=payload), \
         patch.object(ks.tq, "kv_batch_put") as put, patch.object(ks, "score", return_value=1.0):
        full, stats = sampler.sample(1, "train", 96)
    matrix = put.call_args.kwargs["fields"]["rm_scores"].values()
    assert matrix[-1].item() == 1. and matrix.sum() == 1 and len(matrix) == 2*n
    assert full is b and stats["if/backprop_rollouts"] == n and stats["if/active_groups"] == 1


if __name__ == "__main__":
    assert not torch.cuda.is_available()
    sampler_test()
    print("OK sampler retains all 1536 samples including 95 uniform groups")
    x, gx = run_loss(0.001)
    y, gy = run_loss(0.005)
    z, gz = run_loss(0.005, equal=True)
    assert x > 0 and gx.abs().sum() > 0 and z == 0 and not gz.any()
    torch.testing.assert_close(y, x*5, rtol=1e-5, atol=1e-8)
    torch.testing.assert_close(gy, gx*5, rtol=1e-5, atol=1e-8)
    print("OK veRL loss and gradients scale by 5, masked tokens and equal-policy KL are zero")
