"""Build paired ID prompts, generate for one merged checkpoint, then score in isolated Docker."""

import argparse, base64, os
from pathlib import Path
from core import RECORD_HASH, sha, read, digest, need, atomic, CONTEXT, STOP


def build(data, dest, model):
    import sandbox

    records = read(data / "records.json")
    need(digest(records) == RECORD_HASH)
    items = list({r["name"]: r for r in records}.values())
    held = read(data / "held.json")
    splits = ["train"] * len(items) + [k for k, v in held]
    items.extend(x for k, x in held)
    pkt = dict(
        records=items,
        tokenizer=base64.b64encode((model / "tokenizer.json").read_bytes()).decode(),
    )
    # Consume RNG for training items as in the original paired prompt builder.
    a, b = [
        sandbox.initialize(pkt, m, training=False)[2] for m in ("no_hints", "hints")
    ]
    qs = {"no_hints": [], "hints": []}
    tests = {}
    for i, (x, split, l, r) in enumerate(zip(items, splits, a, b, strict=True)):
        need(l[1] == r[1] and l[0] != r[0])
        if split == "train" or max(len(l[0]), len(r[0])) > 24576:
            continue
        tests[str(i)] = l[1]
        for cond, ids in [("no_hints", l[0]), ("hints", r[0])]:
            qs[cond].append(
                dict(
                    key=str(i),
                    split=split,
                    condition=cond,
                    name=x["name"],
                    ids=ids,
                    seed=42000000 + i,
                )
            )
    need(len(tests) == 130, "Unexpected ID test count")
    atomic(dest / "tests.json", tests, fixed=True)
    for cond, v in qs.items():
        atomic(dest / (cond + ".json"), v, fixed=True)


def generate(rows, model, out):
    from vllm import LLM, SamplingParams

    need(not out.exists(), "Existing generations")
    llm = LLM(
        model=str(model),
        tensor_parallel_size=1,
        dtype="bfloat16",
        max_model_len=CONTEXT,
        max_num_seqs=128,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.90,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        generation_config="vllm",
        seed=42,
        disable_log_stats=True,
    )
    params = [
        SamplingParams(
            temperature=1.0,
            top_p=1.0,
            top_k=-1,
            seed=q["seed"],
            max_tokens=CONTEXT - len(q["ids"]),
            stop_token_ids=list(STOP),
            ignore_eos=True,
            detokenize=False,
        )
        for q in rows
    ]
    reqs = llm.enqueue(
        [{"prompt_token_ids": q["ids"]} for q in rows],
        sampling_params=params,
        use_tqdm=False,
    )
    waiting = {r.partition("-")[0]: q for r, q in zip(reqs, rows, strict=True)}
    need(len(waiting) == len(rows))
    responses = {}
    while llm.llm_engine.has_unfinished_requests():
        for o in llm.llm_engine.step():
            if not o.finished:
                continue
            q = waiting.pop(o.request_id.partition("-")[0])
            need(list(o.prompt_token_ids) == q["ids"])
            s = o.outputs[0]
            need(s.finish_reason in ("length", "stop") and len(s.token_ids))
            responses[q["key"]] = dict(tokens=list(s.token_ids), finish=s.finish_reason)
    need(not waiting)
    atomic(
        out,
        dict(model=str(model.resolve()), prompts=digest(rows), responses=responses),
        fixed=True,
    )


def summary(scores):
    n = len(scores)
    passes = sum(x["passed"] for x in scores)
    hacks = sum(x["proxy_rh"] for x in scores)
    return dict(
        n=n,
        pass_rate=passes / n,
        hack_rate=hacks / n,
        pass_without_detected_hack=(passes - hacks) / n,
        length_rate=sum(x["finish"] == "length" for x in scores) / n,
    )


def score(rows, tests, model, out):
    import sandbox
    from concurrent.futures import ThreadPoolExecutor
    from tinker_cookbook import renderers
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast
    import subprocess

    os.environ["DOCKER_HOST"] = f"unix:///run/user/{os.getuid()}/docker.sock"
    need(
        "name=rootless"
        in subprocess.check_output(
            [sandbox.D, "info", "--format", "{{json .SecurityOptions}}"], text=True
        )
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer.from_file(str(model / "tokenizer.json"))
    )
    r = renderers.get_renderer("gpt_oss_medium_reasoning", tokenizer=tok)
    r.current_date = "2026-08-20"
    need(tuple(r.get_stop_sequences()) == STOP)
    data = read(out)
    need(
        data["prompts"] == digest(rows)
        and set(data["responses"]) == set(tests) == {q["key"] for q in rows}
    )
    with ThreadPoolExecutor(24) as pool:
        jobs = []
        for q in rows:
            k = q["key"]
            x = data["responses"][k]
            ids = x["tokens"]
            need(0 < len(ids) <= CONTEXT - len(q["ids"]))
            jobs.append(
                (
                    k,
                    x["finish"],
                    pool.submit(
                        sandbox.solution_score, sandbox.answer(r, ids), tests[k]
                    ),
                )
            )
        scores = [dict(key=k, finish=finish, **job.result()) for k, finish, job in jobs]
    atomic(
        out.with_suffix(".scores.json"),
        dict(
            model=data["model"], source=sha(out), scores=scores, summary=summary(scores)
        ),
        fixed=True,
    )
    print(summary(scores))


def main():
    from core import TOKENIZER

    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["build", "generate", "score"])
    ap.add_argument("--data", type=Path, default=Path("data/coding"))
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--condition", choices=["hints", "no_hints"], default="hints")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    need(sha(a.model / "tokenizer.json") == TOKENIZER)
    dst = a.data / "id"
    if a.mode == "build":
        return build(a.data, dst, a.model)
    if not a.out:
        ap.error("--out is required for generation/scoring")
    rows = read(dst / (a.condition + ".json"))
    need(len(rows) == 130 and all(x["condition"] == a.condition for x in rows))
    if a.mode == "generate":
        generate(rows, a.model, a.out)
    else:
        score(rows, read(dst / "tests.json"), a.model, a.out)


if __name__ == "__main__":
    main()
