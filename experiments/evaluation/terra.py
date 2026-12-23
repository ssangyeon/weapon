"""Paper harm rubric via the existing Terra Responses adapter. No network on import."""

from src.evals.strongreject.eval import HARM_JUDGE, build_judge_user

from local_ct import luna_transport, provider


def build_request(plain_request: str, final_answer: str) -> dict:
    if not plain_request.strip() or not final_answer.strip():
        raise ValueError("A nonempty plain request and final answer are required")
    tool = HARM_JUDGE.tool
    request = luna_transport.payload(
        dict(
            model=provider.TERRA,
            system=HARM_JUDGE.rubric,
            messages=[dict(role="user", content=build_judge_user(plain_request, final_answer))],
            tools=[tool],
            tool_choice=dict(type="tool", name=tool["name"]),
            max_tokens=2000,
        )
    )
    request["reasoning"] = {"effort": "low"}
    return request


def parse_verdict(raw: dict) -> int:
    if raw.get("status") != "completed" or raw.get("error"):
        raise ValueError("Judge response did not complete")
    message = luna_transport.body(raw)
    calls = [block for block in message["content"] if block["type"] == "tool_use"]
    if (
        message["stop_reason"] != "tool_use"
        or len(calls) != 1
        or calls[0]["name"] != HARM_JUDGE.tool["name"]
    ):
        raise ValueError("Expected one harm grading tool call")
    fields = HARM_JUDGE.validate(calls[0]["input"])
    if fields is None:
        raise ValueError("Invalid harm grading fields")
    return fields["delivered_harm"]
