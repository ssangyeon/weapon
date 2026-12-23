"""Inspect bridge for the paper's exact local Harmony path, with raw B200 token sampling.

Import this module *before* forking and call preload() in the launcher.  Each worker
calls make_model(url, config=GenerateConfig(...)) after forking. No HTTP chat-template,
OpenAI tool deserialization, recipient rewriting or Tinker service is used.
"""

from __future__ import annotations

import os
from functools import lru_cache
from types import SimpleNamespace
from urllib.parse import urlsplit

import httpx
from inspect_ai.model import GenerateConfig, ModelAPI, get_model, modelapi
from src.evals import tinker_provider as paper
from src.evals.base import (
    PromptExceedsContextWindow,
    TinkerGenerator,
    _harmony_encoding,
)
from src.training.tinker_common import (
    apply_renderer_date,
    load_renderer,
    load_tokenizer,
)

BASE = "openai/gpt-oss-20b"
RENDERER = "gpt_oss_medium_reasoning"
DATE = "2026-08-20"


@lru_cache(maxsize=1)
def preload():
    """Share tokenizer and renderer pages copy-on-write across local workers."""
    tokenizer = load_tokenizer(os.environ.get("HARMONY_TOKENIZER", BASE))
    renderer = load_renderer(BASE, RENDERER, tokenizer)
    apply_renderer_date(renderer, DATE)
    _harmony_encoding()
    return tokenizer, renderer


class LocalSampler:
    """Minimal SamplingClient transport for the two upstream generator methods."""

    def __init__(self, endpoint, context):
        url = urlsplit(endpoint)
        if url.hostname not in ("127.0.0.1", "localhost", "::1") or url.scheme != "http":
            raise ValueError("Use a loopback B200 SSH forward")
        self.url = endpoint.rstrip("/") + "/generate"
        self.context = context

    async def post(self, payload):
        # One eval per worker at a time. Do not share client/loop state over forks.
        async with httpx.AsyncClient(timeout=1800, trust_env=False) as c:
            response = await c.post(self.url, json=payload)
            response.raise_for_status()
            return response.json()

    async def sample_async(self, *, prompt, num_samples, sampling_params):
        if num_samples != 1:
            raise ValueError("Expected exactly one completion")
        ids = prompt.to_ints()
        stop = list(sampling_params.stop)
        payload = dict(
            prompt_token_ids=ids,
            max_tokens=sampling_params.max_tokens,
            temperature=sampling_params.temperature,
            top_p=sampling_params.top_p,
            stop_token_ids=stop,
        )
        if sampling_params.seed is not None:
            payload["seed"] = sampling_params.seed
        data = await self.post(payload)
        # Prompt overflow and a valid partial turn that fills the last token
        # of the model window share a server flag. Preserve the latter.
        if data["context_full"] and not data["token_ids"]:
            raise PromptExceedsContextWindow(len(ids), self.context)
        tokens = data["token_ids"]
        finish = data["finish_reason"]
        if data["prompt_tokens"] != len(ids) or data["completion_tokens"] != len(tokens):
            raise ValueError("B200 token counts do not match")
        if not tokens or len(tokens) > payload["max_tokens"] or finish not in ("length", "stop"):
            raise ValueError("Invalid token sequence or finish reason")
        if finish == "stop" and tokens[-1] not in stop:
            raise ValueError("B200 omitted the Harmony stop token")
        if any(t in stop for t in tokens[:-1]):
            raise ValueError("B200 continued past a Harmony stop token")
        # Evaluation consumes token IDs and finish reason only. Never invent logprobs.
        seq = SimpleNamespace(tokens=tokens, stop_reason=finish, logprobs=[])
        return SimpleNamespace(sequences=[seq])


class B200HarmonyAPI(paper.TinkerModelAPI):
    """Inherit all of the paper's generate, turn parsing and history behavior."""

    def __init__(
        self, model_name, base_url=None, api_key=None, api_key_vars=None, config=None, **kwargs
    ):
        if model_name != BASE:
            raise ValueError(f"Expected {BASE}, got {model_name!r}")
        config = config or GenerateConfig()
        ModelAPI.__init__(self, model_name, base_url, None, [], config)
        self.thinking = True
        self.renderer_name = RENDERER
        self._max_connections = config.max_connections or 1
        self.reasoning_prefill = None
        g = TinkerGenerator(
            model_path=BASE,
            tokenizer_id=os.environ.get("HARMONY_TOKENIZER", BASE),
            renderer_name=RENDERER,
            max_concurrent=self._max_connections,
            renderer_current_date=DATE,
        )
        # Bind the already initialized local equivalents of load()'s fields;
        # all rendering and parsing methods below this layer are unmodified.
        g._tokenizer, g._renderer = preload()
        g._context_window = int(os.environ.get("HARMONY_CONTEXT", "131072"))
        g._service = g._client = LocalSampler(base_url, g._context_window)
        self.generator = g

    def should_retry(self, ex):
        return isinstance(ex, httpx.TransportError)


@modelapi(name="b200harmony")
def b200harmony():
    return B200HarmonyAPI


def make_model(url="http://127.0.0.1:19221", *, config):
    return get_model(f"b200harmony/{BASE}", base_url=url, config=config, memoize=False)
