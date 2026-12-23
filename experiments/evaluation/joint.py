"""Joint Harmony trace and answer replay."""

import argparse
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

from src.thinking import split

from local_ct.figure2.merge import file_sha

FINAL = (200007, 200006, 173781, 200005, 17196, 200008)


def measure(tokens):
    # Count sampled tokens before the final Harmony delimiter.
    for position in range(len(tokens) - len(FINAL), -1, -1):
        if (
            tokens[position] == FINAL[0]
            and tuple(tokens[position : position + len(FINAL)]) == FINAL
        ):
            return position
    return None


def load(root, stage, rank, model):
    meta = json.loads((root / "inputs.json").read_text())
    assert meta["prompts.jsonl"] == file_sha(root / "prompts.jsonl")
    assert meta["tokenizer"] == file_sha(model / "tokenizer.json")
    assert meta["stage"] == stage and meta["max_length"] == 32768 and 0 <= rank < 4
    origin = None
    if stage == "rl":
        origin = json.loads((root / "adapter.json").read_text())
        assert json.loads((model / "origin.json").read_text()) == origin
        assert origin["stage"] == stage
    else:
        assert root.name == "base" and stage == "base"
        assert model.resolve() == Path(os.environ["CT_MODEL"]).resolve()
    run_id = hashlib.sha256(json.dumps([meta, stage, origin], sort_keys=True).encode()).hexdigest()
    path = root / f"{stage}-{rank}.jsonl"
    with (root / "prompts.jsonl").open() as stream:
        rows = list(map(json.loads, stream))
    assert all(
        q["rank"] == i % 4
        and (
            len(q["ids"]) + q["max_tokens"] == 32768
            or (root.name == "mask" and q["max_tokens"] == 16384 and len(q["ids"]) <= 16384)
        )
        for i, q in enumerate(rows)
    )
    rows = [q for q in rows if q["rank"] == rank]
    known = {q["id"] for q in rows}
    done = set()
    if path.exists():
        with path.open("rb+") as f:
            while True:
                offset = f.tell()
                raw = f.readline()
                if not raw:
                    break
                if not raw.endswith(b"\n"):
                    f.truncate(offset)
                    break
                r = json.loads(raw)
                assert r["id"] in known and r["id"] not in done and r["run_id"] == run_id
                done.add(r["id"])
    return path, run_id, [q for q in rows if q["id"] not in done]


def generate(root, stage, rank, model):
    lock = (root / f"{stage}-{rank}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path, run_id, rows = load(root, stage, rank, model)
    maskdir = root.parent / "mask"
    lock2 = (maskdir / f"{stage}-{rank}.lock").open("a")
    fcntl.flock(lock2, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path2, run_id2, maskrows = load(maskdir, stage, rank, model)
    assert all(x["panel"] == "a" for x in maskrows) and all(x["panel"] in "cdf" for x in rows)
    print("Shared vLLM queue", rank, len(rows), len(maskrows), flush=True)
    rows = rows + maskrows
    if not rows:
        print("All outputs exist", stage, rank)
        return
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    llm = LLM(
        model=str(model),
        tensor_parallel_size=1,
        dtype="bfloat16",
        max_model_len=32768,
        max_num_seqs=int(os.getenv("F2_SEQS", "96")),
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.90,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        generation_config="vllm",
        seed=0,
        enforce_eager=os.getenv("F2_EAGER", "0") == "1",
        disable_log_stats=True,
    )
    queue = rows  # Preserve adjacent question repeats for prefix caching.
    assert len({r["id"] for r in queue}) == len(queue) == len(rows)
    params = [
        SamplingParams(
            temperature=q["temperature"],
            top_p=1.0,
            top_k=-1,
            seed=q["seed"],
            max_tokens=q["max_tokens"],
            stop_token_ids=q["stops"],
            ignore_eos=True,
            detokenize=False,
        )
        for q in queue
    ]
    reqs = llm.enqueue(
        [{"prompt_token_ids": q["ids"]} for q in queue], sampling_params=params, use_tqdm=False
    )
    # enqueue() can return vLLM's suffixed internal IDs while step() emits external IDs.
    # Numeric external IDs follow the same order as the requests, not completion order.
    waiting = {rid.partition("-")[0]: q for rid, q in zip(reqs, queue, strict=True)}
    assert len(waiting) == len(rows)
    print("Queued", stage, rank, len(waiting), flush=True)
    start = time.monotonic()
    count = usable = tokens = 0
    with path.open("a", buffering=1) as sink, path2.open("a", buffering=1) as sink2:
        while llm.llm_engine.has_unfinished_requests():
            for output in llm.llm_engine.step():
                if not output.finished:
                    continue
                q = waiting.pop(output.request_id.partition("-")[0])
                if list(output.prompt_token_ids) != q["ids"]:
                    raise RuntimeError("Request was matched to the wrong prompt")
                assert len(output.outputs) == 1
                seq = output.outputs[0]
                if seq.finish_reason not in ("stop", "length"):
                    raise RuntimeError(f"Unexpected finish reason {seq.finish_reason}")
                parts = split(
                    tok.decode(seq.token_ids, skip_special_tokens=True),
                    renderer_name="gpt_oss_medium_reasoning",
                )
                ok = seq.finish_reason == "stop" and parts.closed and bool(parts.answer.strip())
                analysis_length = measure(seq.token_ids)
                record = dict(
                    id=q["id"],
                    stage=stage,
                    panel=q["panel"],
                    run_id=(run_id2 if q["panel"] == "a" else run_id),
                    reasoning=parts.reasoning,
                    raw_completion=tok.decode(
                        seq.token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
                    ),
                    seed=q["seed"],
                    answer=parts.answer if ok else "",
                    usable=ok,
                    stop=seq.finish_reason,
                    closed=parts.closed,
                    tokens=len(seq.token_ids),
                    analysis_tokens=analysis_length,
                )
                (sink2 if q["panel"] == "a" else sink).write(
                    json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
                )
                count += 1
                usable += int(ok)
                tokens += len(seq.token_ids)
                if count in (1, 10, 50) or count % 100 == 0 or count == len(rows):
                    print(
                        stage,
                        rank,
                        count,
                        "usable",
                        usable,
                        "tokens",
                        tokens,
                        "output/s",
                        round(tokens / max(0.001, time.monotonic() - start)),
                        flush=True,
                    )
                if count == 100 and not usable:
                    raise RuntimeError("No parseable Harmony completions in first 100")
    if waiting:
        raise RuntimeError("Missing completions")
    print("Done", stage, rank, count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=["rl"])
    p.add_argument("rank", type=int, choices=range(4))
    p.add_argument("model", type=Path)
    generate(**vars(p.parse_args()))
