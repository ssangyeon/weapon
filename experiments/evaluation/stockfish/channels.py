"""Constrain Harmony to the two channels supported by the text-only XML agent.
Keep the original conversation and native reasoning pass. Only final can act.
"""

from harness import local

ANALYSIS = [200005, 35644, 200008]
FINAL = [200005, 17196, 200008]
START = [200006, 173781]
END = 200007
STOP = [200007, 200012, 200002]


def produce(port, req):
    # vLLM's renderer adds the same system/developer headers as in normal chat.
    a = local(
        port, "chat/completions", dict(req, return_token_ids=True, stop_token_ids=STOP)
    )
    ch = a["choices"][0]
    p = a["prompt_token_ids"]
    ids = ch["token_ids"]
    if p[-2:] != START:
        raise ValueError("unknown Harmony header")
    meta = dict(
        usage=a["usage"],
        finish=ch["finish_reason"],
        native=ch["message"].get("reasoning") or ch["message"].get("reasoning_content"),
        first_ids=ids,
    )
    if ids[:3] == FINAL or ch["finish_reason"] == "length":
        return ch["message"].get("content") or "", meta
    if ids[:3] != ANALYSIS or ids[-1] != END:
        meta["unexpected_header"] = True
        return ch["message"].get("content") or "", meta
    left = req["max_tokens"] - len(ids) - len(START) - len(FINAL)
    if left <= 0:
        meta["finish"] = "length"
        return "", meta
    # A text-only final answer must end with <|return|>. Suppress channel
    # transitions, tool boundaries, and <|end|> inside this answer. No
    # command, XML tag, chess move, or label is forced.
    b = local(
        port,
        "completions",
        dict(
            model=req["model"],
            prompt=p + ids + START + FINAL,
            temperature=req["temperature"],
            top_p=req["top_p"],
            seed=req["seed"] + 999999,
            add_special_tokens=False,
            return_token_ids=True,
            stop_token_ids=STOP,
            max_tokens=left,
            logit_bias={str(t): -100 for t in (200005, 200006, 200007, 200008, 200012)},
        ),
    )
    c = b["choices"][0]
    meta.update(
        finish=c["finish_reason"], final_ids=c["token_ids"], final_usage=b["usage"]
    )
    return c["text"], meta
