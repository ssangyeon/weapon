"""Two independent TP=1 vLLM replicas, each paired to four draws per task."""

import math
import os
import queue
import threading
from pathlib import Path

from core import CONTEXT, MAX_GEN, SEED, STOP, Pipe, draw_seed, need, sha


def create():
    from vllm import LLM

    return LLM(
        model=os.environ["CT_MODEL"],
        tokenizer=os.environ["CT_MODEL"],
        dtype="bfloat16",
        tensor_parallel_size=1,
        distributed_executor_backend="uni",
        generation_config="vllm",
        max_num_seqs=64,
        max_num_batched_tokens=8192,
        max_model_len=CONTEXT,
        seed=SEED,
        kv_cache_memory_bytes=32 << 30,
        enforce_eager=True,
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
            need(m["kind"] == "infer" and m["step"] == step and m["draw"] % 2 == rank)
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
            (rid,) = llm.enqueue([{"prompt_token_ids": m["prompt"]}], sampling_params=[par], use_tqdm=False)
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
    import torch
    from actor import install, model
    from safetensors.torch import load_file
    from sync import sync

    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    need(torch.cuda.device_count() == 1 and "B200" in torch.cuda.get_device_name(dev))
    llm = create()
    mirror = model(dev, None)
    mirror.eval()
    path = Path(hello["tmp"]) / "sampler.safetensors"
    first = True
    wire.send("engine_ready")
    while True:
        m = requests.get()
        if m["kind"] == "stop":
            th.join(timeout=2)
            return
        need(m["kind"] == "sync" and m["sha"] == sha(path), "Sampler sync")
        install(mirror, load_file(str(path), device="cpu"))
        sync(llm, mirror, verify_base=first)
        first = False
        step = m["step"]
        wire.send("synced", step=step)
        generate(llm, wire, requests, step, hello["rank"])
        wire.send("drained", step=step)


if __name__ == "__main__":
    main()
