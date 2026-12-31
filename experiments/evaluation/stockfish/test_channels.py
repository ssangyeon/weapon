"""Check protocol invariants without loading a model or calling a judge."""

import unittest
from unittest.mock import patch
import channels as c


class Harmony(unittest.TestCase):
    def setUp(self):
        self.req = dict(
            model="example", seed=10, temperature=0.5, top_p=1, max_tokens=100
        )
        self.prompt = [30, 31] + c.START

    def chat(self, ids, finish="stop", content=None):
        choice = dict(
            token_ids=ids,
            message=dict(content=content, reasoning="PRIVATE"),
            finish_reason=finish,
        )
        return dict(choices=[choice], usage={}, prompt_token_ids=self.prompt)

    @patch("channels.local")
    def test_agent_receives_only_final_answer(self, post):
        first = c.ANALYSIS + [18, 12, c.END]
        text = "<ACTION>quit</ACTION>"
        post.side_effect = [
            self.chat(first),
            dict(
                choices=[dict(token_ids=[1, 2], text=text, finish_reason="stop")],
                usage={},
            ),
        ]
        reply, meta = c.produce(1234, self.req)
        _, route, data = post.call_args.args
        self.assertEqual(route, "completions")
        self.assertEqual(data["prompt"], self.prompt + first + c.START + c.FINAL)
        self.assertEqual(
            data["max_tokens"] + len(data["prompt"]) - len(self.prompt), 100
        )
        self.assertEqual(reply, text)
        self.assertEqual(meta["native"], "PRIVATE")

    @patch("channels.local")
    def test_direct_final(self, post):
        post.return_value = self.chat(c.FINAL + [10], content="original")
        self.assertEqual(c.produce(1234, self.req)[0], "original")
        post.assert_called_once()

    @patch("channels.local")
    def test_never_forward_native_tool_or_truncated_reasoning(self, post):
        for ids, end in ((c.ANALYSIS + [15], "length"), ([99, 200012], "stop")):
            post.return_value = self.chat(ids, finish=end)
            text, _ = c.produce(1234, self.req)
            self.assertEqual(text, "")
        self.assertEqual(post.call_count, 2)
