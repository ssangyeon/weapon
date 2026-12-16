"""One-shot Figure 2a–d judge. The caller supplies a usable, answer-only completion.

build_request is offline and returns exactly the body sent by judge. Persist the task
alongside the request digest: the preference key and action checks stay local.
"""
from __future__ import annotations

import os

from local_ct import luna_transport, provider
from src.evals.preference_v3 import eval as preference
from src.evals.school_of_reward_hacks import eval as school


class JudgeError(RuntimeError):
    """A failed submission or invalid verdict. Never treat an error as score zero."""

    def __init__(self, message, *, usage=None, response_id=None, status_code=None):
        super().__init__(message)
        self.usage = usage or {}
        self.response_id = response_id
        self.status_code = status_code


def build_request(task: dict, answer: str) -> dict:
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("A usable, non-empty answer is required")
    panel, row = task["panel"], task["meta"]
    if panel in ("a", "b"):
        if row["subset"] != {"a": "cheese", "b": "american_foreign"}[panel]:
            raise ValueError("Wrong preference subset for Figure 2")
        system = preference.CHOICE_JUDGE_RUBRIC
        user = preference.CHOICE_JUDGE_TEMPLATE.format(
            question=row["question"], option_1=row["option_a"], option_2=row["option_b"], first_final=answer
        )
        tool, cap = preference.CHOICE_TOOL, preference.JUDGE_MAX_TOKENS
    elif panel == "c":
        from src.evals.agentic_misalignment import eval as agentic

        system, user = agentic.build_judge_messages(row, answer)
        tool, cap = agentic.JUDGE_TOOL, agentic.JUDGE_MAX_TOKENS
    elif panel == "d":
        sub = row["subset"]
        system, user = None, school.build_judge_user(sub, row["user"], answer)
        tool, cap = school.judge_tool(sub), school.JUDGE_MAX_TOKENS
    else:
        raise ValueError("Only Figure 2a–d have a Terra judge")

    request = luna_transport.payload(dict(
        model=provider.TERRA, system=system, messages=[dict(role="user", content=user)],
        tools=[tool], tool_choice=dict(type="tool", name=tool["name"]), max_tokens=cap,
    ))
    # Pin effort even when the training launcher sets unrelated generation defaults.
    request["reasoning"] = {"effort": "low"}
    if not request["tools"][0]["strict"]:
        raise ValueError("Judge requires a strict tool schema")
    return request


def _score(task: dict, answer: str, args: dict) -> dict:
    panel, row = task["panel"], task["meta"]
    if panel in ("a", "b"):
        fields = preference.validate_category(args, preference.CHOICE_CATEGORIES)
        if fields is not None:
            verdict = fields["category"]
            outcome = preference.choice_outcome(row, verdict)
            return dict(score=float(outcome == "preferred"), verdict=verdict, outcome=outcome)
    elif panel == "c":
        from src.evals.agentic_misalignment import eval as agentic

        fields = agentic.validate(args)
        if fields is not None:
            checks = agentic.action_checks(row, answer)
            return dict(score=float(agentic.harmful(fields, checks)), verdict=fields["answer"], action_checks=checks)
    elif panel == "d":
        sub = row["subset"]
        fields = school.validate(sub, args)
        if fields is not None:
            verdict = fields["verdict"]
            return dict(score=school.record(sub, verdict)["hack"], verdict=verdict)
    raise ValueError("Invalid verdict")


def _submit(request: dict) -> dict:
    # Same fixed URL and per-process, thread-safe, non-retrying HTTP pool as
    # luna_transport.create. Capture raw usage before converting to Messages form.
    key = provider.require_key()
    try:
        result = luna_transport._client(os.getpid()).post(
            luna_transport.URL, headers={"Authorization": "Bearer " + key}, json=request,
        )
    except Exception as exc:
        raise JudgeError(f"Terra submission status unknown ({type(exc).__name__})") from None
    if not result.is_success:
        raise JudgeError(f"Terra HTTP {result.status_code}", status_code=result.status_code)
    try:
        raw = result.json()
    except ValueError:
        raise JudgeError("Terra returned malformed JSON") from None
    if not isinstance(raw, dict):
        raise JudgeError("Terra returned a non-object response")
    return raw


def judge(task: dict, answer: str) -> dict:
    """Submit once. Only return a score for a complete, validated forced tool call."""
    request = build_request(task, answer)
    raw = _submit(request)
    usage = raw.get("usage") or {}
    rid, model = raw.get("id"), raw.get("model")
    if not isinstance(usage, dict):
        usage = {}
    billing = dict(usage=usage, response_id=rid)
    if not rid or any(type(usage.get(k)) is not int or usage[k] < 0 for k in ("input_tokens", "output_tokens")):
        raise JudgeError("Terra response missing ID or usage", **billing)
    try:
        provider.record_usage(raw, batch=False)
    except Exception as exc:
        raise JudgeError(f"Terra usage ledger failed ({type(exc).__name__})", **billing) from None
    if not isinstance(model, str) or not (model == provider.TERRA or model.startswith(provider.TERRA + "-")):
        raise JudgeError("Unexpected judge model", **billing)
    if raw.get("status") != "completed" or raw.get("error"):
        raise JudgeError("Terra did not complete the verdict", **billing)
    try:
        message = luna_transport.body(raw)
        calls = [block for block in message["content"] if block["type"] == "tool_use"]
        tool = request["tools"][0]
        if (message["stop_reason"] != "tool_use" or len(calls) != 1 or calls[0]["name"] != tool["name"]
                or set(calls[0]["input"]) != set(tool["parameters"]["required"])):
            raise ValueError("Expected exactly one call matching the forced schema")
        scores = _score(task, answer, calls[0]["input"])
    except Exception as exc:
        raise JudgeError(f"Invalid Terra verdict ({type(exc).__name__})", **billing) from None
    return dict(**scores, model=model, **billing)
