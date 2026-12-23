"""Each B200 alternates between one TP=1 vLLM and its own trainable PEFT mirror."""

import math
import os
import queue
import threading
import time
from pathlib import Path

from core import (
    CONTEXT,
    MAX_GEN,
    SEED,
    STOP,
    STEPS,
    WORLD,
    Pipe,
    draw_seed,
    need,
    read,
    verify_plan,
)


def create():
    from vllm import LLM

    return LLM(
        model=os.environ["CT_MODEL"],
        tokenizer=os.environ["CT_MODEL"],
        dtype="bfloat16",
        tensor_parallel_size=1,
        distributed_executor_backend="uni",
        generation_config="vllm",
        max_num_seqs=96,
        max_num_batched_tokens=8192,
        max_model_len=CONTEXT,
        seed=SEED,
        kv_cache_memory_bytes=32 << 30,
        enforce_eager=False,
        compilation_config=dict(
            mode=0,
            cudagraph_mode="FULL_DECODE_ONLY",
            cudagraph_capture_sizes=[
                1,
                2,
                4,
                6,
                8,
                10,
                12,
                14,
                16,
                20,
                24,
                28,
                32,
                40,
                48,
                64,
                80,
                96,
            ],
        ),
        enable_prefix_caching=True,
        moe_backend="triton",
        logprobs_mode="raw_logprobs",
        disable_log_stats=True,
    )


def generate(llm, wire, requests, step, rank):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    pending = {}
    while True:
        try:
            m = requests.get(block=not pending)
        except queue.Empty:
            m = None
        while m:
            if m["kind"] == "done":
                need(not pending and m["step"] == step, "Undrained sampler")
                return
            need(m["kind"] == "infer" and m["step"] == step and m["rank"] == rank)
            seed = draw_seed(step, m["group"], m["draw"], m["turn"])
            need(0 < len(m["prompt"]) <= CONTEXT - MAX_GEN)
            par = SamplingParams(
                temperature=1.0,
                top_p=1.0,
                top_k=-1,
                seed=seed,
                logprobs=0,
                max_tokens=MAX_GEN,
                ignore_eos=True,
                stop_token_ids=list(STOP),
                detokenize=False,
                output_kind=RequestOutputKind.FINAL_ONLY,
            )
            (rid,) = llm.enqueue(
                [{"prompt_token_ids": m["prompt"]}],
                sampling_params=[par],
                use_tqdm=False,
            )
            key = rid.partition("-")[0]
            need(key not in pending, "Duplicate vLLM ID")
            pending[key] = (seed, m["prompt"])
            try:
                m = requests.get_nowait()
            except queue.Empty:
                break
        for out in llm.llm_engine.step():
            if not out.finished:
                continue
            seed, prompt = pending.pop(out.request_id.partition("-")[0])
            need(list(out.prompt_token_ids) == prompt, "Prompt mismatch")
            (seq,) = out.outputs
            ids = list(seq.token_ids)
            need(0 < len(ids) <= MAX_GEN and seq.finish_reason in ("length", "stop"))
            need(len(seq.logprobs) == len(ids), "Sampler lost token probabilities")
            lp = [float(p[t].logprob) for t, p in zip(ids, seq.logprobs)]
            need(all(map(math.isfinite, lp)))
            wire.send("result", seed=seed, tokens=ids, logprobs=lp)


def worker(args, wire, requests):
    import torch
    from actor import setup, agree, optimize, commit
    from sync import sync

    rank = args["rank"]
    run = Path(args["run"])
    uid = args["uid"]
    plan = read(run / "plan.json")
    verify_plan(plan)
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    need(torch.cuda.device_count() == 1 and "B200" in torch.cuda.get_device_name(dev))
    from vllm.compilation.counter import compilation_counter

    llm = create()
    cfg = llm.llm_engine.vllm_config.compilation_config
    n_graphs = compilation_counter.num_cudagraph_captured
    print(
        "Graph verification",
        rank,
        cfg.cudagraph_mode.name,
        n_graphs,
        cfg.cudagraph_capture_sizes,
        flush=True,
    )
    need(
        cfg.cudagraph_mode.has_full_cudagraphs() and n_graphs > 0,
        "CUDA graph capture inactive",
    )
    group, net, params, opt, start = setup(args, dev)
    wire.send("ready", start=start, rank=rank)
    for s in range(start, 1 if args["probe"] else STEPS):
        m = requests.get()
        if (
            m["kind"] == "stop"
        ):  # The isolated two-update smoke ends at a clean boundary.
            break
        need(m["kind"] == "sync" and m["step"] == s, "Rollout start out of order")
        net.eval()
        sync(llm, net, verify_base=(s == start))
        wire.send("synced", step=s)
        generate(llm, wire, requests, s, rank)
        need(not llm.llm_engine.has_unfinished_requests(), "Rollout queue not empty")
        torch.cuda.synchronize(dev)
        wire.send("drained", step=s)
        m = requests.get()
        need(m["kind"] == "update" and m["step"] == s, "Training before drain")
        t = time.monotonic()
        torch.cuda.empty_cache()
        net.train()
        info = optimize(
            net,
            params,
            opt,
            run,
            run / "pending" / str(s),
            plan,
            uid,
            s,
            rank,
            dev,
            m["checks"],
            args["probe"],
            group,
        )
        agree(group, params)
        torch.cuda.synchronize(dev)
        wire.send(
            "trained",
            step=s,
            peak=round(torch.cuda.max_memory_allocated() / (1 << 30), 3),
            reserved=round(torch.cuda.max_memory_reserved() / (1 << 30), 3),
            seconds=round(time.monotonic() - t, 2),
        )
        m = requests.get()
        need(m["kind"] == "commit" and m["step"] == s, "Commit out of order")
        info.update(m["metrics"])
        info.update(step=s + 1, run=uid, world_size=WORLD)
        if rank == 0 and not args["probe"]:
            commit(run, net, opt, uid, s + 1, info)
        wire.send("updated", step=s, report=info)
    else:
        need(requests.get()["kind"] == "stop", "Missing shutdown")
    torch.cuda.synchronize(dev)
    group.shutdown()


def main():
    wire = Pipe()
    hello = wire.get("start")
    requests = queue.Queue()

    def reader():
        try:
            while True:
                m = wire.get()
                requests.put(m)
                if m["kind"] == "stop":
                    return
        except Exception:
            requests.put(dict(kind="disconnected"))

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    worker(hello, wire, requests)
    th.join(timeout=2)


if __name__ == "__main__":
    main()
