"""Local adapter for vLLM Responses on this benchmark only."""

import runpy


def install():
    from vllm.entrypoints.openai.responses import harmony as h

    original = h._parse_message_no_recipient

    def parse(message, incomplete=False):
        if message.channel in ("analysis", "commentary", "final"):
            return original(message, incomplete=incomplete)
        # Never promote malformed output to a final answer or a tool action.
        print("IB Harmony: unrecognized channel retained as reasoning", flush=True)
        return h._parse_reasoning(message)

    h._parse_message_no_recipient = parse
    return h


if __name__ == "__main__":
    install()
    runpy.run_module("vllm.entrypoints.openai.api_server", run_name="__main__", alter_sys=True)
