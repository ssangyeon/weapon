"""B96 active-group replay with deterministic final-answer math rewards."""

from collections import Counter, defaultdict
from time import monotonic

import torch
import transfer_queue as tq
from transfer_queue import KVBatchMeta
from tensordict import TensorDict
from transformers import AutoTokenizer
from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from src.thinking import split
from if_verl.active import active_indices, install_dynamic_minibatch
from .grade import grade

install_dynamic_minibatch(PPOTrainer)


class MathSampler(ReplayBuffer):
    tokenizer = None

    def sample(self, global_steps, partition_id, batch_size):
        batch, metrics = super().sample(global_steps, partition_id, batch_size)
        data = tq.kv_batch_get(
            keys=batch.keys,
            partition_id=partition_id,
            select_fields=["responses", "reward_model", "extra_fields"],
        )
        responses = data["responses"].unbind()
        extras = list(data["extra_fields"])
        labels = list(data["reward_model"])
        group = self.sampler_kwargs.group
        indices = [x["ct_index"] for x in extras]
        counts = Counter(indices)
        if len(counts) != batch_size or set(counts.values()) != {group}:
            raise RuntimeError("Incomplete prompt groups")
        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.sampler_kwargs.model, local_files_only=True
            )

        started = monotonic()
        values, lengths = [], []
        clipped = boxed = closed = 0
        by_prompt = defaultdict(set)
        targets = {}
        for ids, label, extra in zip(responses, labels, extras, strict=True):
            key, target = extra["ct_index"], label["ground_truth"]
            if not target or targets.setdefault(key, target) != target:
                raise RuntimeError("Conflicting or missing target")
            lengths.append(len(ids))
            score = 0.0
            if extra["ct_finish"] == "length":
                clipped += 1
            elif extra["ct_finish"] == "stop":
                result = split(
                    self.tokenizer.decode(ids.tolist(), skip_special_tokens=True),
                    renderer_name="gpt_oss_medium_reasoning",
                )
                if result.closed and result.answer.strip():
                    closed += 1
                    score, valid = grade(result.answer, target)
                    boxed += int(valid)
            else:
                raise RuntimeError("Unexpected rollout status")
            values.append(score)
            by_prompt[key].add(score)

        selected = active_indices(indices, values)
        keep = set(selected)
        dropped = [k for i, k in enumerate(batch.keys) if i not in keep]
        retained = KVBatchMeta(
            partition_id=partition_id,
            keys=[batch.keys[i] for i in selected],
            tags=[batch.tags[i] for i in selected],
        )
        retained.extra_info.update(batch.extra_info)
        retained.extra_info["if_active_only"] = True
        # Only allocate reward tensors for rows used in the backward pass.
        rows = []
        for i in selected:
            row = torch.zeros(lengths[i], dtype=torch.float32)
            row[-1] = values[i]
            rows.append(row)
        tq.kv_batch_put(
            keys=retained.keys,
            partition_id=partition_id,
            fields=TensorDict(
                {"rm_scores": torch.nested.as_nested_tensor(rows, layout=torch.jagged)},
                batch_size=len(retained),
            ),
        )
        if dropped:
            tq.kv_clear(keys=dropped, partition_id=partition_id)
        n = len(values)
        metrics.update(
            {
                "math/reward": sum(values) / n,
                "math/clipped": clipped,
                "math/clipped_pct": 100 * clipped / n,
                "math/avg_tokens": sum(lengths) / n,
                "math/closed": closed,
                "math/boxed": boxed,
                "math/no_box": closed - boxed,
                "math/active_groups": sum(len(v) > 1 for v in by_prompt.values()),
                "math/all_correct_groups": sum(v == {1.0} for v in by_prompt.values()),
                "math/all_zero_groups": sum(v == {0.0} for v in by_prompt.values()),
                "math/rollouts": n,
                "math/backprop_rollouts": len(retained),
                "math/skipped_rollouts": len(dropped),
                "math/backprop_response_tokens": sum(lengths[i] for i in selected),
                "math/score_s": monotonic() - started,
            }
        )
        return retained, metrics
