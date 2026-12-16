"""Unclipped tokenwise importance sampling against vLLM behavior log-probs."""
from verl.trainer.ppo.core_algos import register_policy_loss, agg_loss


@register_policy_loss("ct_importance")
def ct_importance(old_log_prob, log_prob, advantages, response_mask, loss_agg_mode,
                  config, rollout_is_weights=None, **kwargs):
    if rollout_is_weights is not None:
        raise ValueError("Do not apply a second importance correction")
    delta = (log_prob.float() - old_log_prob.float()).masked_fill(~response_mask.bool(), 0)
    ratio = delta.exp()
    loss = agg_loss(-advantages * ratio, response_mask, loss_agg_mode, **config.global_batch_info)
    mean_ratio = (ratio.detach() * response_mask).sum() / response_mask.sum().clamp_min(1)
    return loss, {"actor/ct_ratio": mean_ratio.item()}

# PEFT Linear derives from nn.Module first and ABC second. veRL 0.10's general
# ABC shim changes __class__ layout on Python 3.12. Keep the head fully sharded.
from contextlib import nullcontext
from verl.utils import fsdp_utils as fu
from peft.tuners.lora.layer import Linear as PeftLinear
_abc_context = fu.maybe_patch_fsdp_module
def _ct_fsdp_context(module):
    return nullcontext() if isinstance(module, PeftLinear) else _abc_context(module)
fu.maybe_patch_fsdp_module = _ct_fsdp_context
