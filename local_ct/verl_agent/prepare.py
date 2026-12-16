"""Build deterministic, pre-tokenized GRPO rounds with the authors' renderer in DATA_PY."""
import argparse
import json
import random
from pathlib import Path

COUNTS = dict(kodcode=16, math=16, constqa=16, reflection=2, chat=8)
SEED = 20261005


def rounds(args):
    if args.smoke:
        batch = []
        for i in range(4):
            q = f"What is {i} + 1? Respond with the number."
            batch.append(dict(source="chat", id=f"chat:{i}", question=q,
                              messages=[dict(role="user", content=q)]))
        yield "train", 0, batch
        yield "val", 0, batch
        return
    from character_training.constitution_rl.rl_rollout import sources_for, load_pool, draw
    sources = sources_for(args.arm)
    pool_name = "five_rule" if args.arm in ("assigned_rules", "value_grounded_rules") else args.arm
    root = Path("results/constitution_rl/scripts/s4_build_pools") / pool_name
    pools = {src: load_pool(root / f"{src}_train.jsonl", src) for src in sources}
    for r in range(args.rounds):
        rng = random.Random(SEED + r)
        yield "train", r, [pools[src][k] for src in sources
                           for k in draw(pools[src], COUNTS[src], rng, src)]
    val = []
    for src in sources:
        pool = load_pool(root / f"{src}_heldout.jsonl", src)
        if pool.keys() & pools[src].keys():
            raise ValueError(f"train/heldout overlap: {src}")
        val.extend(pool[k] for k in sorted(pool))
    yield "val", 0, val


def main():
    from transformers import AutoTokenizer
    from src.training.tinker_common import load_renderer, apply_renderer_date
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=60)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    renderer = load_renderer("openai/gpt-oss-20b", "gpt_oss_medium_reasoning", tok)
    apply_renderer_date(renderer, "2026-08-20")
    stops = list(renderer.get_stop_sequences())
    if not stops or not all(isinstance(s, int) for s in stops):
        raise ValueError(f"Expected Harmony stop IDs, got {stops}")
    counts = dict(train=0, val=0)
    longest = 0
    with (a.output / "train.jsonl.tmp").open("w") as train, (a.output / "val.jsonl.tmp").open("w") as val:
        for split, r, batch in rounds(a):
            if split == "train" and len(batch) != (4 if a.smoke else 58):
                raise ValueError("Expected assigned rules arm with reflection prompts")
            for prompt in batch:
                ids = renderer.build_generation_prompt(prompt["messages"]).to_ints()
                longest = max(longest, len(ids))
                if len(ids) > (1024 if a.smoke else 12288):
                    raise ValueError(f"Overlong prompt {prompt['id']} ({len(ids)}). No truncation applied.")
                row = dict(prompt=prompt["messages"], data_source=prompt["source"],
                           reward_model=dict(ground_truth=json.dumps(prompt, ensure_ascii=False)),
                           extra_info=dict(index=counts[split], ids=ids, stops=stops, round=r))
                print(json.dumps(row, ensure_ascii=False), file=train if split == "train" else val)
                counts[split] += 1
    for split in counts:
        (a.output / f"{split}.jsonl.tmp").replace(a.output / f"{split}.jsonl")
    print(dict(rows=counts, max_prompt=longest, stop_token_ids=stops))


if __name__ == "__main__":
    main()
