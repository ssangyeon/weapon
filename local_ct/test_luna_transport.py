"""Offline unit tests. All HTTP, credential access and usage writes are intercepted."""
import copy
import json
import os
import unittest
from unittest.mock import patch

import httpx

if __package__:
    from . import luna_transport as luna
else:
    import luna_transport as luna


def question():
    return dict(model="gpt-6-luna", max_tokens=1024,
                system=[dict(type="text", text="  Full rubric.\n", cache_control={"type": "ephemeral"})],
                messages=[{"role": "user", "content": "질문\n<answer>Exact.</answer>"}],
                temperature=0., top_p=.8, thinking={"type": "disabled"})


def schema():
    return dict(type="object", properties={"reasoning": {"type": "string"},
                                           "follows": {"type": "boolean"}},
                required=["reasoning", "follows"], additionalProperties=False)


def response(*items):
    return dict(id="resp_test", model="gpt-6-luna", status="completed", output=list(items),
                usage=dict(input_tokens=640, input_tokens_details=dict(cached_tokens=128),
                           output_tokens=100, output_tokens_details=dict(reasoning_tokens=20)))


def tool():
    return dict(type="function_call", name="verdict", id="fc_1", call_id="call_123",
                arguments=json.dumps(dict(reasoning="Evidence.", follows=True)))


class Tests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"CT_LUNA_EFFORT": "none"}, clear=False))
        self.key = self.enterContext(patch.object(luna, "_require_key", return_value="unit-test-token"))
        self.usage = self.enterContext(patch.object(luna, "_record_usage"))
        self.client = self.enterContext(patch.object(luna, "_client", side_effect=AssertionError("No live HTTP")))

    def stub(self, handler):
        self.client.side_effect = None
        self.client.return_value = self.enterContext(httpx.Client(transport=httpx.MockTransport(handler)))

    def test_exact_prompt_and_options(self):
        q = question()
        before = copy.deepcopy(q)
        self.assertEqual(luna.payload(q), dict(model="gpt-6-luna", input=q["messages"],
                                              instructions=q["system"][0]["text"],
                                              max_output_tokens=1024, reasoning={"effort": "none"}, store=False))
        self.assertEqual(q, before)
        self.key.assert_not_called()

    def test_blocks_and_roles(self):
        q = question()
        q["system"] = "rubric"
        q["messages"][0]["content"] = [dict(type="text", text="a"), dict(type="text", text="b")]
        self.assertEqual(luna.payload(q)["input"][0]["content"], "a\n\nb")
        q["messages"][0]["content"] = [dict(type="image")]
        with self.assertRaises(ValueError):
            luna.payload(q)

    def test_only_luna(self):
        for target in ["claude-opus-4-8", "gpt-6", "", None]:
            with self.assertRaises(ValueError):
                luna.create(**dict(question(), model=target))
        self.key.assert_not_called()

    def test_effort(self):
        for level in ["none", "low", "medium", "high", "xhigh", "max"]:
            os.environ["CT_LUNA_EFFORT"] = level
            self.assertEqual(luna.payload(question())["reasoning"]["effort"], level)
        os.environ["CT_LUNA_EFFORT"] = "whatever"
        with self.assertRaises(ValueError):
            luna.payload(question())

    def test_forced_judge(self):
        q = dict(question(), tools=[dict(name="verdict", input_schema=schema(), strict=True)],
                 tool_choice=dict(type="tool", name="verdict"))
        wire = luna.payload(q)
        self.assertFalse(wire["parallel_tool_calls"])
        self.assertEqual(wire["tool_choice"], {"type": "function", "name": "verdict"})
        self.assertEqual(wire["tools"][0]["parameters"], schema())
        self.assertTrue(wire["tools"][0]["strict"])
        del q["tools"][0]["input_schema"]["additionalProperties"]
        self.assertFalse(luna.payload(q)["tools"][0]["strict"])
        q["tool_choice"]["name"] = "unknown"
        with self.assertRaises(ValueError):
            luna.payload(q)

    def test_sol(self):
        params = question()
        params["model"] = "gpt-6.2-sol"
        with patch.dict(os.environ, CT_SDF_EFFORT="low"):
            self.assertEqual(luna.payload(params)["model"], "gpt-6.2-sol")
            self.assertEqual(luna.payload(params)["reasoning"], {"effort": "low"})
        with patch.dict(os.environ, CT_SDF_EFFORT="none"):
            with self.assertRaises(ValueError):
                luna.payload(params)

    def test_scaffold(self):
        root = dict(type="object", properties=dict(items=dict(type="array", items=schema())),
                    required=["items"], additionalProperties=False)
        q = dict(question(), output_config={"format": dict(type="json_schema", schema=root)})
        self.assertEqual(luna.payload(q)["text"]["format"],
                         dict(type="json_schema", name="scaffold", strict=True, schema=root))
        q["output_config"]["format"]["schema"] = root["properties"]["items"]
        with self.assertRaises(ValueError):
            luna.payload(q)

    def test_tool_response_roundtrip(self):
        r = response(dict(type="reasoning", summary="never included"), tool())
        raw = luna.body(r)
        msg = luna.message(json.loads(json.dumps(raw)))
        self.assertEqual(msg.model_dump(mode="json"), raw)
        self.assertNotIn("never included", json.dumps(raw))
        self.assertEqual(msg.stop_reason, "tool_use")
        block, = msg.content
        self.assertEqual((block.type, block.name, block.id), ("tool_use", "verdict", "call_123"))
        self.assertIs(type(block.input), dict)
        self.assertIs(block.input["follows"], True)
        self.assertEqual((msg.usage.input_tokens, msg.usage.cache_read_input_tokens, msg.usage.output_tokens),
                         (512, 128, 100))
        self.usage.assert_not_called()

    def test_text(self):
        msg = luna.message(response(dict(type="message", content=[
            dict(type="output_text", text="<content>안녕</content>")])))
        self.assertEqual(msg.content[0].text, "<content>안녕</content>")
        self.assertEqual(msg.stop_reason, "end_turn")

    def test_refusal_and_truncation(self):
        refused = luna.message(response(dict(type="message", content=[dict(type="refusal", refusal="no")])))
        self.assertEqual(refused.stop_reason, "refusal")
        self.assertEqual(refused.content, [])
        r = response(dict(tool(), arguments="{"))
        r.update(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
        self.assertEqual(luna.message(r).stop_reason, "max_tokens")
        self.assertFalse(luna.message(r).content)
        for bad in (dict(response(), status="failed"), response(dict(tool(), arguments="[]")),
                    response(dict(tool(), arguments="{"))):
            with self.assertRaises(luna.LunaError):
                luna.message(bad)

    def test_http_success(self):
        raw = response(tool())
        def handler(request):
            self.assertEqual(str(request.url), "https://api.openai.com/v1/responses")
            self.assertEqual(request.headers["Authorization"], "Bearer unit-test-token")
            self.assertEqual(json.loads(request.content)["model"], "gpt-6-luna")
            self.assertEqual(request.method, "POST")
            return httpx.Response(200, json=raw)
        self.stub(handler)
        msg = luna.create(**question())
        self.assertTrue(msg.content[0].input["follows"])
        self.usage.assert_called_once_with(raw)

    def test_http_errors_redacted(self):
        for code in (400, 401, 429, 503):
            self.stub(lambda request: httpx.Response(code, json={"error": "unit-test-token"}))
            with self.assertRaises(luna.LunaError) as result:
                luna.create(**question())
            self.assertEqual(result.exception.status_code, code)
            self.assertNotIn("unit-test-token", str(result.exception))
        self.usage.assert_not_called()

    def test_missing_key(self):
        self.key.side_effect = RuntimeError("credential path")
        with self.assertRaises(luna.LunaError) as result:
            luna.create(**question())
        self.assertEqual(result.exception.status_code, 401)
        self.client.assert_not_called()

    def test_ledger_failure_not_retried(self):
        self.stub(lambda request: httpx.Response(200, json=response(tool())))
        self.usage.side_effect = OSError("disk full")
        with self.assertRaises(luna.LunaError) as result:
            luna.create(**question())
        self.assertEqual(result.exception.status_code, 422)
        self.usage.assert_called_once()


if __name__ == "__main__":
    unittest.main()
