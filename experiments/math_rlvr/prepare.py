"""Build a deterministic, train-only pool from the cached MATH dataset."""

import os, json, hashlib, random, sys, tempfile
from collections import Counter
from pathlib import Path
import pyarrow as pa
from transformers import AutoTokenizer
from src.training.tinker_common import load_renderer, apply_renderer_date
from math_b96.grade import extract

REV = "21a5633873b6a120296cce3e2df9d5550074f4a3"
SOURCE = Path(os.getenv("MATH_CACHE", "cache/hf/datasets/EleutherAI___hendrycks_math"))
SUFFIX = "\n\n" + r"Put your final answer in a single \boxed{} in simplest form."


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return pa.ipc.open_stream(str(p)).read_all().to_pylist()


def norm(s):
    return " ".join(s.split())


def prepare(out):
    paths = sorted(SOURCE.glob(f"*/0.0.0/{REV}/hendrycks_math-train.arrow"))
    assert len(paths) == 7
    # Use test only to exclude duplicate problem texts.
    test = [p.with_name("hendrycks_math-test.arrow") for p in paths]
    excluded = {norm(r["problem"]) for p in test for r in read(p)}
    bench = Path(os.environ["IFBENCH_TEST"])
    excluded.update(norm(r["prompt"]) for r in map(json.loads, bench.open()))
    model = os.environ["CT_MODEL"]
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    renderer = load_renderer("openai/gpt-oss-20b", "gpt_oss_medium_reasoning", tok)
    apply_renderer_date(renderer, "2026-08-20")
    stops = list(renderer.get_stop_sequences())
    ref = json.loads(next(open("results/if-rlvr/base96s8/data/train.jsonl")))
    assert stops == ref["extra_info"]["stops"]
    assert renderer.build_generation_prompt(ref["prompt"]).to_ints() == ref["extra_info"]["ids"]
    raw = [(p.parents[2].name, i, r) for p in paths for i, r in enumerate(read(p))]
    assert len(raw) == 7500
    random.Random(42).shuffle(raw)
    seen, counts, drops = set(), Counter(), Counter()
    topics, levels = Counter(), Counter()
    max_len = 0
    with (out / "train.jsonl").open("w") as train, (out / "val.jsonl").open("w") as val:
        for topic, idx, row in raw:
            question = row["problem"].strip()
            key = norm(question)
            if not key or key in excluded or key in seen:
                drops["duplicate_or_overlap"] += 1
                continue
            answer = extract(row["solution"])
            if not answer:
                drops["no_unique_box"] += 1
                continue
            if r"\boxed" in question or "<|" in question:
                drops["control_markup"] += 1
                continue
            msg = [dict(role="user", content=question + SUFFIX)]
            ids = renderer.build_generation_prompt(msg).to_ints()
            if len(ids) > 2048:
                drops["prompt_over_2048"] += 1
                continue
            assert extract(r"\boxed{" + answer + "}") == answer
            seen.add(key)
            max_len = max(max_len, len(ids))
            split = "val" if counts["val"] < 96 else "train"
            entry = dict(
                prompt=msg,
                data_source="hendrycks_math",
                reward_model={"ground_truth": answer},
                extra_info=dict(
                    index=len(seen) - 1,
                    ids=ids,
                    stops=stops,
                    round=-1,
                    source_id=f"{topic}:{idx}",
                    level=row["level"],
                ),
            )
            print(json.dumps(entry, ensure_ascii=False), file=val if split == "val" else train)
            counts[split] += 1
            if split == "train":
                topics[topic] += 1
                levels[row["level"]] += 1
    assert counts["train"] >= 6144 and counts["val"] == 96 and len(topics) == 7
    meta = dict(
        model=model,
        revision=REV,
        source="EleutherAI/hendrycks_math",
        seed=42,
        source_split="train",
        counts=counts,
        drops=drops,
        train_topics=topics,
        train_levels=levels,
        max_prompt_tokens=max_len,
        suffix=SUFFIX,
        source_sha256={str(p): digest(p) for p in paths + test + [bench]},
        sha256={p.name: digest(p) for p in out.glob("*.jsonl")},
    )
    (out / "ready.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(counts, drops, topics, "max prompt tokens", max_len, flush=True)


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    if dest.exists():
        raise SystemExit("Data already prepared. Use check to verify existing files.")
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        tmp = Path(td) / "data"
        tmp.mkdir()
        prepare(tmp)
        tmp.rename(dest)
