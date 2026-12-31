"""Synchronous on-policy replay with deterministic per-domain reward routing."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import gzip
import json
import os
import time
import torch
import transfer_queue as tq
from transfer_queue import KVBatchMeta
from tensordict import TensorDict
from transformers import AutoTokenizer
from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from src.thinking import split
from if_verl.active import active_indices, install_dynamic_minibatch
from .settings import settings
from .judge import score_other, score_code, tests

install_dynamic_minibatch(PPOTrainer)
HOME = Path(__file__).resolve().parent
OUT = HOME.parents[1] / "results" / HOME.name
_, _, COUNTS = settings(HOME.name)
DOMAINS = ("if", "math", "code")


class MixedSampler(ReplayBuffer):
    tokenizer = None

    def sample(self, global_steps, partition_id, batch_size):
        batch, metrics = super().sample(global_steps, partition_id, batch_size)
        data = tq.kv_batch_get(
            keys=batch.keys,
            partition_id=partition_id,
            select_fields=["responses", "reward_model", "extra_fields"],
        )
        tokens = data["responses"].unbind()
        extras = list(data["extra_fields"])
        labels = list(data["reward_model"])
        ids = [int(x["ct_index"]) for x in extras]
        start = (int(global_steps) - 1) * 96
        expected = Counter({k: 16 for k in range(start, start + 96)})
        if (
            batch_size != 96
            or Counter(ids) != expected
            or any(x["ct_round"] != global_steps - 1 for x in extras)
        ):
            raise RuntimeError(
                f"Unexpected step {global_steps}: {len(ids)} rows, {min(ids)}..{max(ids)}, batch {batch_size}"
            )
        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.sampler_kwargs.model, local_files_only=True
            )
            self.order = json.loads((HOME / "data/order.json").read_text())
            self.truth = [
                json.loads(s)["reward_model"]["ground_truth"]
                for s in (HOME / "data/train.jsonl").open()
            ]
            tests()
        domains = [self.order[k][0] for k in ids]
        if Counter(domains) != Counter({k: 16 * v for k, v in COUNTS.items()}):
            raise ValueError("Unbalanced domains")
        if any(x["ground_truth"] != self.truth[k] for x, k in zip(labels, ids, strict=True)):
            raise ValueError("Target drift")
        t = time.monotonic()
        lengths = [len(v) for v in tokens]
        outputs = [v.tolist() for v in tokens]
        results = [None] * len(ids)
        futures = {}
        # Start the slowest code checks first. Never invoke a shell on a completion.
        with ThreadPoolExecutor(
            max_workers=min(24, max(1, len(os.sched_getaffinity(0)) // 2))
        ) as pool:
            for i in sorted(range(len(ids)), key=lambda i: domains[i] != "code"):
                status = extras[i]["ct_finish"]
                if status == "length":
                    results[i] = (0.0, "length")
                    continue
                if status != "stop" or not outputs[i]:
                    raise ValueError("Bad generation")
                parsed = split(
                    self.tokenizer.decode(outputs[i], skip_special_tokens=True),
                    renderer_name="gpt_oss_medium_reasoning",
                )
                if not parsed.closed or not parsed.answer.strip():
                    results[i] = (0.0, "empty")
                    continue
                if domains[i] == "code":
                    futures[i] = pool.submit(score_code, parsed.answer, ids[i])
                else:
                    results[i] = score_other(domains[i], parsed.answer, self.truth[ids[i]])
            for i, future in futures.items():
                results[i] = future.result()
        scores = [r[0] for r in results]
        if not all(0 <= s <= 1 for s in scores):
            raise RuntimeError("Invalid score")
        selected = active_indices(ids, scores)
        keep = set(selected)
        by_prompt = defaultdict(set)
        for k, v in zip(ids, scores, strict=True):
            by_prompt[k].add(v)
        stats = {"step": int(global_steps), "judge_s": time.monotonic() - t}
        for domain in DOMAINS:
            ix = [i for i, d in enumerate(domains) if d == domain]
            group_ids = {ids[i] for i in ix}
            statuses = Counter(results[i][1] for i in ix)
            stats[domain] = dict(
                prompts=len(group_ids),
                rollouts=len(ix),
                reward=sum(scores[i] for i in ix) / len(ix),
                mean_tokens=sum(lengths[i] for i in ix) / len(ix),
                clipped=statuses["length"] / len(ix),
                active_groups=sum(len(by_prompt[k]) > 1 for k in group_ids),
                backprop_tokens=sum(lengths[i] for i in ix if i in keep),
                statuses=dict(statuses),
            )
            metrics.update(
                {domain + "/" + k: v for k, v in stats[domain].items() if k != "statuses"}
            )
        metrics["mix/judge_s"] = stats["judge_s"]
        metrics["mix/active_groups"] = sum(len(v) > 1 for v in by_prompt.values())
        # Keep the scored token IDs, separate from optimizer completion and durable checkpoints.
        dst = OUT / "scored"
        dst.mkdir(exist_ok=True)
        p = dst / f"{global_steps:03d}"
        with gzip.open(str(p) + ".tmp", "wt", compresslevel=1) as f:
            for i, k in enumerate(ids):
                print(
                    json.dumps(
                        [k, domains[i], extras[i]["ct_finish"], *results[i], outputs[i]],
                        separators=(",", ":"),
                    ),
                    file=f,
                )
        Path(str(p) + ".tmp").replace(str(p) + ".jsonl.gz")
        tmp = p.with_suffix(".partial")
        tmp.write_text(json.dumps(stats, indent=2))
        tmp.replace(p.with_suffix(".json"))
        print("MIX_SCORED", json.dumps(stats), flush=True)
        dropped = [k for i, k in enumerate(batch.keys) if i not in keep]
        retained = KVBatchMeta(
            partition_id=partition_id,
            keys=[batch.keys[i] for i in selected],
            tags=[batch.tags[i] for i in selected],
        )
        retained.extra_info.update(batch.extra_info)
        retained.extra_info["if_active_only"] = True
        rewards = []
        for i in selected:
            row = torch.zeros(lengths[i], dtype=torch.float32)
            row[-1] = scores[i]
            rewards.append(row)
        tq.kv_batch_put(
            keys=retained.keys,
            partition_id=partition_id,
            fields=TensorDict(
                {"rm_scores": torch.nested.as_nested_tensor(rewards, layout=torch.jagged)},
                batch_size=len(retained),
            ),
        )
        if dropped:
            tq.kv_clear(keys=dropped, partition_id=partition_id)
        return retained, metrics
