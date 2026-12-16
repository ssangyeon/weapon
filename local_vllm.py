"""Use a loopback vLLM /v1/completions endpoint for base-model context distillation.

The authors' cookbook renderer supplies the prompt and stop IDs. Never retokenize
text from an API server: the Harmony channel boundaries are training data.
"""
from __future__ import annotations

import asyncio
import http.client
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from dataclasses import dataclass
from urllib.parse import urlsplit

MODEL = "openai/gpt-oss-20b"
BACKEND = "vllm_harmony_tokens_v1"
DEFAULT_URL = "http://127.0.0.1:8000/v1"


@dataclass(frozen=True)
class Completion:
    tokens: list[int]
    stop_reason: str


class RetryableError(Exception):
    """Transient HTTP status."""


def _ids(value, name):
    if not isinstance(value, list) or not value or any(type(i) is not int or i < 0 for i in value):
        raise ValueError(f"{name} must contain nonempty, nonnegative integer token IDs")
    return value


def _parse(data, request):
    if not isinstance(data, dict) or data.get("model") != request["model"]:
        raise ValueError("vLLM did not return the requested base model")
    choices = data.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("expected one completion")
    choice = choices[0]
    if choice.get("prompt_token_ids") != request["prompt"]:
        raise ValueError("missing or changed prompt IDs; check vLLM return_token_ids support")
    tokens = _ids(choice.get("token_ids"), "vLLM token_ids")
    if len(tokens) > request["max_tokens"]:
        raise ValueError("vLLM exceeded the generation budget")
    reason = choice.get("finish_reason")
    if reason not in ("stop", "length"):
        raise ValueError(f"unexpected vLLM finish reason: {reason!r}")
    stops = request["stop_token_ids"]
    if any(t in stops for t in tokens[:-1]):
        raise ValueError("generation continued after a Harmony stop")
    if (tokens[-1] in stops) != (reason == "stop"):
        raise ValueError("vLLM finish reason disagrees with the final Harmony token")
    return Completion(tokens, reason)


class LocalSampler:
    """One client per sampling run. Retain the original per-example seed and limits."""

    def __init__(self, model, max_concurrent):
        if model != MODEL:
            raise ValueError(f"teacher must be {MODEL!r}")
        url = urlsplit(os.environ.get("CT_VLLM_BASE_URL", DEFAULT_URL))
        if (url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost", "::1")
                or url.path.rstrip("/") != "/v1" or url.username is not None or url.password is not None
                or url.query or url.fragment):
            raise ValueError("CT_VLLM_BASE_URL must be a loopback http://host:port/v1 endpoint")
        self.host = url.hostname
        self.port = url.port or 80
        self.limit = min(max_concurrent, int(os.environ.get("CT_VLLM_MAX_CONCURRENT", "16")))
        if self.limit < 1:
            raise ValueError("max concurrent requests must be positive")
        self._gate = asyncio.Semaphore(self.limit)
        # asyncio.to_thread uses a default pool of at most 32 threads. Keep a
        # per-loop executor on high-concurrency teacher runs, without taking the
        # default executor away from KodCode or replacing the user's settings.
        self._pool = None

    def _post(self, request):
        # No inherited proxy configuration, redirects or API keys.
        conn = http.client.HTTPConnection(self.host, self.port, timeout=1800)
        try:
            conn.request("POST", "/v1/completions", body=json.dumps(request, allow_nan=False),
                         headers={"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status in (408, 429, 500, 502, 503, 504):
                raise RetryableError(f"vLLM HTTP {response.status}")
            if response.status != 200:
                raise RuntimeError(f"vLLM HTTP {response.status}: {response.read(512).decode(errors='replace')}")
            return json.loads(response.read())
        finally:
            conn.close()

    async def sample(self, prompt, *, max_tokens, temperature, top_p, seed, stop):
        if max_tokens < 1 or not math.isfinite(temperature) or temperature < 0 or not 0 < top_p <= 1:
            raise ValueError("invalid sampling parameters")
        async with self._gate:
            ids = _ids(prompt.to_ints(), "prompt")
            if len(ids) != prompt.length:
                raise ValueError("inconsistent prompt length")
            request = dict(
                model=MODEL, prompt=ids, max_tokens=max_tokens, temperature=temperature,
                top_p=top_p, top_k=-1, seed=seed, n=1, stream=False, echo=False,
                add_special_tokens=False, return_token_ids=True, skip_special_tokens=False,
                stop_token_ids=_ids(list(stop), "stop"), ignore_eos=True,
            )
            for attempt in range(4):
                try:
                    loop = asyncio.get_running_loop()
                    if self.limit > 32 and self._pool is None:
                        self._pool = ThreadPoolExecutor(max_workers=self.limit, thread_name_prefix="ct-vllm")
                    response = await loop.run_in_executor(self._pool, self._post, request)
                    break
                except (OSError, http.client.HTTPException, RetryableError):
                    if attempt == 3:
                        raise
                    await asyncio.sleep(2 ** attempt)
            return _parse(response, request)


async def generate_answers(args, renderer, tokenizer, conversations, seed, on_response):
    """s04 uses special-token-stripped text and a provider stop reason per answer."""
    from src.evals.base import force_thinking_prompt

    sampler = LocalSampler(args.model, args.max_concurrent)
    indexed = iter(enumerate(conversations))
    stop = renderer.get_stop_sequences()

    async def worker():
        for idx, messages in indexed:
            prompt = force_thinking_prompt(renderer, tokenizer, messages, args.renderer)
            result = await sampler.sample(prompt, max_tokens=args.max_tokens, temperature=args.temperature,
                                          top_p=args.top_p, seed=seed, stop=stop)
            on_response(idx, tokenizer.decode(result.tokens, skip_special_tokens=True), result.stop_reason)

    await asyncio.gather(*(worker() for _ in range(sampler.limit)))
