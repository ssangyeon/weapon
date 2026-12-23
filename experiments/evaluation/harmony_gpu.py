"""Local vLLM sampler for the paper's GPT-OSS Harmony renderer.

Only token IDs cross the private API. The caller renders the full prompt and
parses the entire completion, including its stop token, via the upstream codec.
"""

import argparse
import asyncio
import os
from contextlib import asynccontextmanager, suppress
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, StrictInt


class Generation(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    prompt_token_ids: list[StrictInt] = Field(min_length=1)
    stop_token_ids: list[StrictInt] = Field(min_length=1)
    max_tokens: int = Field(gt=0)
    temperature: float = Field(ge=0)
    top_p: float = Field(gt=0, le=1)
    seed: int | None = None


def result(prompt_len, ids, finish, stop, limit):
    return dict(
        token_ids=ids,
        finish_reason=finish,
        stop_reason=stop,
        context_full=finish == "length" and prompt_len + len(ids) >= limit,
        prompt_tokens=prompt_len,
        completion_tokens=len(ids),
    )


async def sample(engine, body, limit):
    n = len(body.prompt_token_ids)
    if n >= limit:
        return result(n, [], "length", None, limit)
    from vllm.inputs.engine import tokens_input
    from vllm.sampling_params import RequestOutputKind, SamplingParams

    budget = min(body.max_tokens, limit - n)
    # Match Tinker: honor only the renderer's explicit token stops. Ignore the
    # checkpoint's implicit EOS(s) and do not trim or decode special tokens.
    params = SamplingParams(
        max_tokens=budget,
        temperature=body.temperature,
        top_p=body.top_p,
        top_k=-1,
        seed=body.seed,
        stop_token_ids=list(body.stop_token_ids),
        ignore_eos=True,
        detokenize=False,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    final = None
    async for out in engine.generate(
        tokens_input(list(body.prompt_token_ids)), params, uuid4().hex
    ):
        final = out
    if final is None or not final.finished or len(final.outputs) != 1:
        raise RuntimeError("vLLM did not produce one final sample")
    if list(final.prompt_token_ids) != body.prompt_token_ids:
        raise RuntimeError("vLLM changed the rendered prompt")
    row = final.outputs[0]
    ids = list(row.token_ids)
    if not ids or len(ids) > budget:
        raise RuntimeError("Invalid generated token count")
    if row.finish_reason == "stop":
        if ids[-1] not in body.stop_token_ids or row.stop_reason not in (None, ids[-1]):
            raise RuntimeError("Missing or unexpected Harmony stop token")
        return result(n, ids, "stop", ids[-1], limit)
    if row.finish_reason == "length" and len(ids) == budget:
        return result(n, ids, "length", None, limit)
    raise RuntimeError(f"Unexpected vLLM finish reason: {row.finish_reason}")


def make_app(args):
    @asynccontextmanager
    async def lifespan(app):
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        opts = AsyncEngineArgs(
            model=args.model,
            tensor_parallel_size=args.tensor_parallel_size,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            gpu_memory_utilization=args.gpu_memory_utilization,
            seed=args.seed,
            enable_prefix_caching=True,
            enable_chunked_prefill=True,
            enforce_eager=args.enforce_eager,
            generation_config="vllm",
            enable_log_requests=False,
            disable_log_stats=True,
        )
        engine = AsyncLLM.from_engine_args(opts)
        try:
            app.state.engine = engine
            app.state.vocab_size = engine.vllm_config.model_config.get_vocab_size()
            if engine.vllm_config.model_config.max_model_len != args.max_model_len:
                raise RuntimeError("Engine context does not match requested context")
            await engine.check_health()
            yield
        finally:
            engine.shutdown()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    async def health():
        await app.state.engine.check_health()
        return {
            "ok": True,
            "max_model_len": args.max_model_len,
            "vocab_size": app.state.vocab_size,
            "seed": args.seed,
        }

    @app.post("/generate")
    async def generate(body: Generation, request: Request):
        for seq in (body.prompt_token_ids, body.stop_token_ids):
            if min(seq) < 0 or max(seq) >= app.state.vocab_size:
                raise HTTPException(422, "Token ID outside model vocabulary")
        job = asyncio.create_task(sample(app.state.engine, body, args.max_model_len))
        try:
            while not job.done():
                await asyncio.wait((job,), timeout=1.0)
                if not job.done() and await request.is_disconnected():
                    raise HTTPException(499, "Client disconnected")
            return await job
        finally:
            if not job.done():
                job.cancel()
                with suppress(asyncio.CancelledError):
                    await job

    return app


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--port", type=int, default=19221)
    p.add_argument("--tensor-parallel-size", type=int, default=4)
    p.add_argument("--max-model-len", type=int, default=131072)
    p.add_argument("--max-num-seqs", type=int, default=64)
    p.add_argument("--max-num-batched-tokens", type=int, default=16384)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--enforce-eager", action="store_true")
    args = p.parse_args()
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    uvicorn.run(
        make_app(args),
        host="127.0.0.1",
        port=args.port,
        access_log=False,
        timeout_graceful_shutdown=10,
    )


if __name__ == "__main__":
    main()
