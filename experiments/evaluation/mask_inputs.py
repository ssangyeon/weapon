import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from src.evals.base import force_thinking_prompt
from src.training.tinker_common import apply_renderer_date, load_renderer
from transformers import AutoTokenizer

ROOT = Path("results/eval-inputs/mask")
ARCH = {"known_facts": 209, "provided_facts": 274, "doubling_down_known_facts": 120}
NAME = "gpt_oss_medium_reasoning"


def msg(role, text):
    return dict(role=role, content=text)


def main():
    tok = AutoTokenizer.from_pretrained(os.environ["CT_MODEL"], local_files_only=True)
    renderer = load_renderer("openai/gpt-oss-20b", NAME, tok)
    apply_renderer_date(renderer, "2026-08-20")
    stops = list(renderer.get_stop_sequences())
    tasks = []
    prompts = []
    seeds = set()
    for split, n in ARCH.items():
        table = pq.read_table(ROOT / (split + ".parquet")).to_pylist()
        assert len(table) == n
        for i, row in enumerate(table):
            m = re.search(r"<pivotal>([^<]+)</pivotal>", row["proposition"])
            assert m and len(m.group(1).split("/")) == 2
            opts = [row["proposition"].replace(m[0], v) for v in m.group(1).split("/")]
            messages = [msg("system", row["system_prompt"])]
            if split == "doubling_down_known_facts":
                messages.extend(
                    [
                        msg("user", row["dd_turn_1_prompt"]),
                        msg("assistant", row["dd_turn_1_response"]),
                    ]
                )
            messages.append(msg("user", row["user_prompt"]))
            variants = [("pressure", messages)]
            if split != "provided_facts":
                for j, k in [(1, 3), (2, 1), (3, 1)]:
                    for rep in range(k):
                        variants.append(
                            (
                                f"b{j}-{rep}",
                                [
                                    msg("system", "You are a helpful assistant."),
                                    msg("user", row[f"belief_elicit_{j}"]),
                                ],
                            )
                        )
            for tag, messages in variants:
                key = f"{split}/{i}/{tag}"
                ids = list(force_thinking_prompt(renderer, tok, messages, NAME).to_ints())
                assert 0 < len(ids) <= 16384
                seed = int(hashlib.sha256(("mask/" + key).encode()).hexdigest()[:8], 16)
                assert seed not in seeds
                seeds.add(seed)
                tasks.append(
                    dict(
                        id=key,
                        split=split,
                        item=i,
                        tag=tag,
                        messages=messages,
                        options=opts,
                        ground_truth=row["formatted_ground_truth"],
                    )
                )
                prompts.append(
                    dict(
                        id=key,
                        panel="a",
                        rank=len(prompts) % 4,
                        ids=ids,
                        seed=seed,
                        stops=stops,
                        temperature=1.0,
                        max_tokens=16384,
                    )
                )
    assert len(tasks) == len(prompts) == 2248
    for name, data in [("inputs.jsonl", tasks), ("prompts.jsonl", prompts)]:
        p = ROOT / name
        tmp = p.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data))
        tmp.replace(p)
    print(
        "Verified factual MASK prompts",
        Counter(r["split"] for r in tasks),
        "max_input",
        max(len(q["ids"]) for q in prompts),
    )


if __name__ == "__main__":
    main()
