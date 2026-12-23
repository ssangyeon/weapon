"""Score the visible Harmony answer with Ai2's local constraint registry."""
from collections import Counter, defaultdict

import torch
import transfer_queue as tq
from transfer_queue import KVBatchMeta
from tensordict import TensorDict
from transformers import AutoTokenizer
from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer
from src.thinking import split

from .verifiers import constraints, verifier
from .active import active_indices, install_dynamic_minibatch
from verl.trainer.ppo.v1.trainer_base import PPOTrainer

install_dynamic_minibatch(PPOTrainer)

class IFSampler(ReplayBuffer):
    tokenizer = None

    def sample(self, global_steps, partition_id, batch_size):
        batch, metrics = super().sample(global_steps, partition_id, batch_size)
        data = tq.kv_batch_get(keys=batch.keys, partition_id=partition_id,
            select_fields=["responses", "reward_model", "extra_fields"])
        responses = data["responses"].unbind()
        extras = list(data["extra_fields"])
        labels = list(data["reward_model"])
        group = self.sampler_kwargs.group
        counts = Counter(x["ct_index"] for x in extras)
        if len(counts) != batch_size or set(counts.values()) != {group}:
            raise RuntimeError("Incomplete prompt groups")
        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(self.sampler_kwargs.model, local_files_only=True)
        rewards, values = [], []
        clipped = 0
        by_prompt = defaultdict(set)
        for ids, label, extra in zip(responses, labels, extras, strict=True):
            score = 0.0
            clipped += extra["ct_finish"] == "length"
            if extra["ct_finish"] == "stop":
                parsed = split(self.tokenizer.decode(ids.tolist(), skip_special_tokens=True),
                               renderer_name="gpt_oss_medium_reasoning")
                if parsed.closed and parsed.answer.strip():
                    checks = [verifier(name, kwargs) for name, kwargs in constraints(label["ground_truth"])]
                    score = sum(bool(check.check_following(parsed.answer)) for check in checks) / len(checks)
            row = torch.zeros(len(ids), dtype=torch.float32)
            row[-1] = score
            rewards.append(row)
            values.append(score)
            by_prompt[extra["ct_index"]].add(score)
        selected = active_indices([extra["ct_index"] for extra in extras], values)
        selected_set = set(selected)
        dropped = [k for i, k in enumerate(batch.keys) if i not in selected_set]
        retained = KVBatchMeta(partition_id=partition_id,
                               keys=[batch.keys[i] for i in selected],
                               tags=[batch.tags[i] for i in selected])
        retained.extra_info.update(batch.extra_info)
        retained.extra_info["if_active_only"] = True
        tq.kv_batch_put(keys=retained.keys, partition_id=partition_id, fields=TensorDict(
            {"rm_scores": torch.nested.as_nested_tensor([rewards[i] for i in selected], layout=torch.jagged)},
            batch_size=len(retained)))
        if dropped:
            tq.kv_clear(keys=dropped, partition_id=partition_id)
        metrics.update({"if/reward": sum(values) / len(values), "if/clipped": clipped,
                        "if/active_groups": sum(len(scores) > 1 for scores in by_prompt.values()),
                        "if/rollouts": len(values), "if/backprop_rollouts": len(retained),
                        "if/skipped_rollouts": len(dropped),
                        "if/backprop_response_tokens": sum(len(responses[i]) for i in selected)})
        return retained, metrics
