"""Luna Responses adapter for the text and forced-tool calls used by character training.

Only create() touches the network. The batch client owns its own submission,
result retrieval and usage ledger. No tool returned by a model is executed here.
"""
from __future__ import annotations

import copy
import json
import os
import re
from functools import lru_cache

import httpx

from local_ct.provider import SOL, TERRA

MODEL = "gpt-6-luna"
URL = "https://api.openai.com/v1/responses"
_EFFORTS = {"none", "low", "medium", "high", "xhigh", "max"}


class LunaError(RuntimeError):
    """Expose an HTTP code to the upstream retry classifier without logging request contents."""

    def __init__(self, text, status_code=422):
        self.status_code = status_code
        super().__init__(text)


def _text(value):
    if isinstance(value, str):
        return value
    if not isinstance(value, list) or not all(
        isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str) for b in value
    ):
        raise ValueError("Only plain text and text blocks are supported")
    return "\n\n".join(b["text"] for b in value)


def _strict(schema):
    """Recognize the closed, fully required JSON schemas used by the upstream judges."""
    if not isinstance(schema, dict):
        return False
    if any(key in schema for key in ("allOf", "oneOf", "not", "if", "then", "else", "patternProperties", "default")):
        return False
    if schema.get("type") == "object":
        props = schema.get("properties", {})
        return (schema.get("additionalProperties") is False and set(props) == set(schema.get("required", ()))
                and all(_strict(v) for v in props.values()))
    if schema.get("type") == "array":
        return _strict(schema.get("items"))
    return schema.get("type") in ("string", "integer", "number", "boolean", "null")


def payload(params):
    """Construct the JSON body of one /v1/responses request, never a batch envelope."""
    model = params.get("model")
    if model not in (MODEL,SOL,TERRA):
        raise ValueError(f"Expected {MODEL}, {SOL} or {TERRA}")
    effort = (os.getenv("CT_SDF_EFFORT","low") if model in (SOL,TERRA)
              else os.getenv("CT_LUNA_EFFORT","none"))
    if model==SOL and effort=="none":
        raise ValueError("GPT-6.2 Sol requires reasoning")
    if effort not in _EFFORTS:
        raise ValueError("Invalid CT_LUNA_EFFORT")
    cap = params["max_tokens"]
    if type(cap) is not int or not 16 <= cap <= 128000:
        raise ValueError("max_tokens must be an integer from 16 to 128000")
    messages = []
    for item in params["messages"]:
        if item["role"] not in ("user", "assistant", "system", "developer"):
            raise ValueError("Unsupported message role")
        messages.append({"role": item["role"], "content": _text(item["content"])})
    if not messages:
        raise ValueError("Expected at least one message")
    # Provider-specific sampling, cache markers and thinking controls are intentionally omitted.
    request = dict(model=model, input=messages, max_output_tokens=cap, store=False,
                   reasoning={"effort": effort})
    if params.get("system"):
        request["instructions"] = _text(params["system"])
    fmt = (params.get("output_config") or {}).get("format")
    if fmt:
        schema = copy.deepcopy(fmt["schema"])
        if fmt.get("type") != "json_schema" or schema.get("type") != "object":
            raise ValueError("Structured output requires a root object JSON schema")
        request["text"] = {"format": dict(type="json_schema", name=fmt.get("name", "scaffold"),
                                           schema=schema, strict=_strict(schema))}
    if params.get("tools"):
        tools = []
        for tool in params["tools"]:
            schema = copy.deepcopy(tool["input_schema"])
            if schema.get("type") != "object":
                raise ValueError("Expected an object schema for function arguments")
            tools.append(dict(type="function", name=tool["name"], description=tool.get("description", ""),
                              parameters=schema, strict=bool(tool.get("strict", True)) and _strict(schema)))
        request.update(tools=tools, parallel_tool_calls=False)
        choice = params.get("tool_choice") or {"type": "auto"}
        kind = choice["type"] if isinstance(choice, dict) else choice
        if kind == "tool":
            if choice["name"] not in {t["name"] for t in tools}:
                raise ValueError("Forced tool not present in tool definitions")
            request["tool_choice"] = dict(type="function", name=choice["name"])
        elif kind in ("auto", "none", "any", "required"):
            request["tool_choice"] = "required" if kind == "any" else kind
        else:
            raise ValueError("Unsupported tool choice")
    elif params.get("tool_choice"):
        raise ValueError("tool_choice requires tool definitions")
    return request


def body(response):
    """Return a serializable Messages-style response. Preserve usage, never expose reasoning blocks."""
    if response.get("type") == "message" and "content" in response:
        return copy.deepcopy(response)
    status = response.get("status")
    if response.get("error") or status not in ("completed", "incomplete"):
        raise LunaError("Luna response failed or is not final")
    incomplete = status == "incomplete"
    details = response.get("incomplete_details") or {}
    truncated = incomplete and details.get("reason") == "max_output_tokens"
    refused = incomplete and not truncated
    content = []
    for item in response.get("output") or ():
        if item["type"] == "message":
            for part in item.get("content", ()):
                if part["type"] == "output_text":
                    content.append(dict(type="text", text=part["text"]))
                elif part["type"] == "refusal":
                    refused = True
        elif item["type"] == "function_call" and not incomplete:
            try:
                fields = json.loads(item["arguments"])
            except (ValueError, TypeError, KeyError):
                raise LunaError("Malformed function arguments") from None
            if not isinstance(fields, dict):
                raise LunaError("Function arguments must be an object")
            content.append(dict(type="tool_use", id=item.get("call_id") or item.get("id"),
                                name=item["name"], input=fields))
    if refused:
        content = []
    stop = ("max_tokens" if truncated else "refusal" if refused else
            "tool_use" if any(c["type"] == "tool_use" for c in content) else "end_turn")
    raw_usage = response.get("usage") or {}
    total = raw_usage.get("input_tokens") or 0
    cached = (raw_usage.get("input_tokens_details") or {}).get("cached_tokens") or 0
    # OpenAI includes cache reads in input_tokens. The upstream code counts them separately.
    usage = dict(input_tokens=total - cached, output_tokens=raw_usage.get("output_tokens") or 0,
                 cache_read_input_tokens=cached, cache_creation_input_tokens=0)
    return dict(id=response.get("id"), model=response.get("model") or (os.getenv("CT_SDF_MODEL","gpt-6.2-sol") if os.getenv("CT_API_STAGE")=="sdf" else MODEL),
                type="message", role="assistant", content=content, stop_reason=stop,
                stop_sequence=None, usage=usage)


class _Record(dict):
    """Small attribute view. Tool arguments remain ordinary JSON dictionaries."""
    def __getattr__(self, name):
        if name in self:
            return self[name]
        raise AttributeError(name)

    def model_dump(self, **kwargs):
        return json.loads(json.dumps(self))


def message(response):
    data = body(response)
    data["content"] = [_Record(block) for block in data["content"]]
    data["usage"] = _Record(data["usage"])
    return _Record(data)


@lru_cache(maxsize=1)
def _client(pid):
    # Thread-safe connection pool for the judge's ThreadPoolExecutor, distinct after a fork.
    return httpx.Client(timeout=httpx.Timeout(600, connect=20), trust_env=False, follow_redirects=False)


def _require_key():
    from local_ct.provider import require_key
    return require_key()


def _record_usage(response):
    from local_ct.provider import record_usage
    record_usage(response, batch=False)


def create(**params):
    """Submit one synchronous call. The caller owns concurrency and retry policy."""
    request = payload(params)
    try:
        key = _require_key()
    except Exception:
        raise LunaError("Luna credential unavailable", 401) from None
    if not isinstance(key, str) or not key.strip():
        raise LunaError("Luna credential unavailable", 401)
    result = _client(os.getpid()).post(URL, headers={"Authorization": "Bearer " + key}, json=request)
    if not result.is_success:
        # Never log the server's full error text. It can echo prompts, tools or a rejected credential.
        request_id = result.headers.get("x-request-id", "")
        tag = f" (request {request_id})" if re.fullmatch(r"req_[A-Za-z0-9_-]{1,96}", request_id) else ""
        raise LunaError(f"Luna Responses HTTP {result.status_code}{tag}", result.status_code)
    response = result.json()
    try:
        _record_usage(response)
    except Exception as exc:
        # Retrying a completed response would be a second paid invocation.
        raise LunaError(f"Luna responded but the usage ledger failed ({type(exc).__name__})") from None
    return message(response)
