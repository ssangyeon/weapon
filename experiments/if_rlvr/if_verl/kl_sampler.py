"""Original IF reward, retaining every rollout for actor KL, including uniform groups."""
from collections import Counter, defaultdict
from functools import lru_cache

import torch
import transfer_queue as tq
from tensordict import TensorDict
from transformers import AutoTokenizer
from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer
from src.thinking import split
from if_verl.verifiers import constraints, verifier

# Only cache parsed labels. Each verifier gets its own instance per response.
_parse = lru_cache(maxsize=256)(constraints)


def score(tokenizer, ids, label):
    parsed = split(tokenizer.decode(ids.tolist(), skip_special_tokens=True),
                   renderer_name="gpt_oss_medium_reasoning")
    if not parsed.closed or not parsed.answer.strip():
        return 0.0
    checks = [verifier(name, kwargs) for name, kwargs in _parse(label)]
    return sum(bool(c.check_following(parsed.answer)) for c in checks) / len(checks)


def terminal_scores(lengths, rewards):
    if min(lengths) < 1:
        raise ValueError("Empty IF trajectory")
    offsets = torch.tensor([0, *lengths], dtype=torch.int64).cumsum(0)
    values = torch.zeros(sum(lengths), dtype=torch.float32)
    values[offsets[1:] - 1] = torch.tensor(rewards, dtype=torch.float32)
    return torch.nested.nested_tensor_from_jagged(values, offsets)


class KLIFSampler(ReplayBuffer):
    tokenizer = None

    def sample(self, global_steps, partition_id, batch_size):
        batch, metrics = super().sample(global_steps, partition_id, batch_size)
        data = tq.kv_batch_get(keys=batch.keys, partition_id=partition_id,
                               select_fields=["responses", "reward_model", "extra_fields"])
        rows = data["responses"].unbind()
        extras = list(data["extra_fields"])
        counts = Counter(x["ct_index"] for x in extras)
        if len(counts) != batch_size or set(counts.values()) != {self.sampler_kwargs.group}:
            raise RuntimeError("Incomplete prompt groups")
        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(self.sampler_kwargs.model, local_files_only=True)
        scores, by_prompt, clipped = [], defaultdict(set), 0
        for ids, label, item in zip(rows, list(data["reward_model"]), extras, strict=True):
            finish = item["ct_finish"]
            value = score(self.tokenizer, ids, label["ground_truth"]) if finish == "stop" else 0.0
            clipped += finish == "length"
            scores.append(value)
            by_prompt[item["ct_index"]].add(value)
        lengths = [len(row) for row in rows]
        fields = TensorDict({"rm_scores": terminal_scores(lengths, scores)}, batch_size=len(batch))
        tq.kv_batch_put(keys=batch.keys, partition_id=partition_id, fields=fields)
        metrics.update({"if/reward": sum(scores) / len(scores), "if/clipped": clipped,
                        "if/active_groups": sum(len(s) > 1 for s in by_prompt.values()),
                        "if/rollouts": len(scores), "if/backprop_rollouts": len(batch),
                        "if/skipped_rollouts": 0, "if/backprop_response_tokens": sum(lengths)})
        return batch, metrics
