"""veRL 0.10 synchronous loop and full-round constitutional reward integration."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import time
from uuid import uuid4

import torch
import transfer_queue as tq
from transfer_queue import KVBatchMeta
from tensordict import TensorDict
from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput
from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer
from verl.trainer.ppo.checkpoint_callback import CheckpointCallback


class HeldoutSchedule(CheckpointCallback):
    """The v0.10 trainer checks test_freq after checkpointing and weight sync."""
    def on_save(self, trainer, global_step, checkpoint_dir, **kwargs):
        from omegaconf import read_write
        # Training checkpoints every step. The paper's rounds are zero-indexed.
        due = (global_step - 1) % 10 == 0 or global_step == trainer.total_training_steps
        with read_write(trainer.config):
            trainer.config.trainer.test_freq = 1 if due else -1


class HarmonyLoop(AgentLoopBase):
    async def run(self, sampling_params, priority=0, **kwargs):
        extra = kwargs["extra_info"]
        ids = list(map(int, extra["ids"]))
        sp = dict(sampling_params, max_tokens=self.rollout_config.response_length,
                  stop_token_ids=list(map(int, extra["stops"])), ignore_eos=True, logprobs=True)
        t = time.monotonic()
        out = await self.server_manager.generate(request_id=uuid4().hex, prompt_ids=ids,
                                                 sampling_params=sp, priority=int(priority))
        if not out.token_ids or out.log_probs is None or len(out.log_probs) != len(out.token_ids):
            raise ValueError("Expected one vLLM behavior log-prob per completion token")
        finish = {"completed": "stop", "stop": "stop", "length": "length"}[out.stop_reason]
        # Defer reward until all members of a group are available.
        return AgentLoopOutput(
            prompt_ids=ids, response_ids=out.token_ids, response_mask=[1] * len(out.token_ids),
            response_logprobs=out.log_probs, num_turns=2, reward_score=0.,
            metrics=dict(generate_sequences=time.monotonic() - t, num_preempted=out.num_preempted or 0),
            extra_fields={**out.extra_fields, "reward_extra_info": {}, "ct_finish": finish,
                          "ct_index": int(extra["index"]), "ct_round": int(extra["round"])},
        )


def _mock_judge(arm, questions, answers, **kwargs):
    return [dict(reward=float(i % 2), follows=bool(i % 2)) for i in range(len(answers))]


class ConstitutionSampler(ReplayBuffer):
    tokenizer = None
    bad_rounds = None

    def sample(self, global_steps, partition_id, batch_size):
        batch, metrics = super().sample(global_steps, partition_id, batch_size)
        opts = self.sampler_kwargs
        train = partition_id == "train"
        group_size = 16 if train and not opts.smoke else 2
        if len(batch) != batch_size * group_size:
            raise RuntimeError("Incomplete rollout. Check worker failures before restarting.")
        data = tq.kv_batch_get(keys=batch.keys, partition_id=partition_id,
                              select_fields=["responses", "reward_model", "extra_fields"])
        def objects(key):
            values = data[key]
            return list(values) if isinstance(values, (list, tuple)) else values.tolist()
        fields = objects("extra_fields")
        prompts = objects("reward_model")
        responses = data["responses"].unbind()
        order = sorted(range(len(batch)), key=lambda i: (fields[i]["ct_index"],
                                                          int(batch.keys[i].rsplit("_", 2)[1])))
        rows = [dict(prompt=json.loads(prompts[i]["ground_truth"]), tokens=responses[i].tolist(),
                     stop_reason=fields[i]["ct_finish"]) for i in order]
        counts = Counter(row["prompt"]["id"] for row in rows)
        if len(counts) != batch_size or set(counts.values()) != {group_size}:
            raise RuntimeError("Invalid GRPO groups")
        if train and {f["ct_round"] for f in fields} != {global_steps - 1}:
            raise RuntimeError("Batch does not correspond to the intended round")
        from local_ct.reward_bridge import score_round
        if self.tokenizer is None:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(opts.model, local_files_only=True)
        if opts.smoke:
            checker, judge = None, _mock_judge
        elif opts.allow_paid:
            from local_ct.isolation import check
            checker, judge = check, None
        else:
            raise PermissionError("A real judge requires --allow-paid")
        digest = sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()[:24]
        out = Path(opts.output) / "scores" / partition_id / str(global_steps) / digest
        scores, stats = score_round(opts.arm, rows, self.tokenizer, out, concurrency=opts.concurrency,
                                    isolated_kodcode=checker, judge_fn=judge,
                                    code_workers=int(os.getenv("CT_CODE_WORKERS","12")))
        if not train and not opts.smoke:
            from local_ct.verl_agent.heldout_metrics import summarize
            summarize(opts.arm, out, global_steps)
        if train and not opts.smoke:
            if self.bad_rounds is None:
                self.bad_rounds = Counter()
            for key, limit in dict(drop_rate=.25, truncated_rate=.05, judge_error_rate=.10).items():
                self.bad_rounds[key] = self.bad_rounds[key] + 1 if stats[key] > limit else 0
                if self.bad_rounds[key] >= 2:
                    raise RuntimeError(f"Consecutive unhealthy rounds for {key}. Inspect {out}")
        keep, drop, rewards = [], [], []
        for idx, score in zip(order, scores, strict=True):
            if train and not score["train"]:
                drop.append(batch.keys[idx])
                continue
            keep.append(idx)
            item = torch.zeros(len(responses[idx]), dtype=torch.float32)
            item[-1] = score["reward"] if train else float(score["correct"])
            rewards.append(item)
        if not keep:
            raise RuntimeError(f"No non-uniform, valid groups. Inspect {out}")
        if drop:
            tq.kv_clear(keys=drop, partition_id=partition_id)
        batch = KVBatchMeta(partition_id=partition_id, keys=[batch.keys[i] for i in keep],
                            tags=[batch.tags[i] for i in keep])
        rm = torch.nested.as_nested_tensor(rewards, layout=torch.jagged)
        tq.kv_batch_put(keys=batch.keys, partition_id=partition_id,
                        fields=TensorDict({"rm_scores": rm}, batch_size=len(batch)))
        metrics.update({"constitution/" + key: value for key, value in stats.items()})
        return batch, metrics
