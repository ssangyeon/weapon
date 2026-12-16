"""Offline test suite: run in patched checkout via python -m unittest -v test_local_vllm."""
import asyncio
import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import local_vllm as local


class Prompt:
    length = 3

    def to_ints(self):
        return [200006, 17, 81]


class Renderer:
    current_date = None
    use_system_prompt = True

    def build_generation_prompt(self, messages):
        assert [m["role"] for m in messages] == ["developer", "user"]
        assert "ChatGPT" in messages[0]["content"]
        return Prompt()

    def get_stop_sequences(self):
        return [200002, 200012]

    def parse_response(self, tokens):
        assert tokens == [15, 16, 200002]
        return (
            {"content": [{"type": "thinking", "thinking": "example"}, {"type": "text", "text": r"\boxed{4}"}]},
            SimpleNamespace(is_stop_sequence=True, value="stop_sequence"),
        )


class Tokenizer:
    def decode(self, ids, *, skip_special_tokens):
        if skip_special_tokens:
            assert ids == [15, 16, 200002]
            return "analysisexampleassistantfinal4"
        assert ids == Prompt().to_ints()
        return "rendered teacher prompt"

    def encode(self, text):
        return [15, 16]


def fake_response(request):
    return {
        "model": local.MODEL,
        "choices": [dict(prompt_token_ids=Prompt().to_ints(), token_ids=[15, 16, 200002],
                         text="must not be used", finish_reason="stop")],
    }


def args_for_test():
    return SimpleNamespace(model=local.MODEL, max_concurrent=32, seed=42, max_tokens=20, temperature=1,
                           top_p=0.95, renderer="gpt_oss_medium_reasoning", current_date="2026-08-20",
                           arm="assigned_rules", run_name="offline", dry_run=False)


class SamplerTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, CT_VLLM_BASE_URL=local.DEFAULT_URL, CT_VLLM_MAX_CONCURRENT="2"))
        self.client = local.LocalSampler(local.MODEL, 16)

    def sample(self):
        return asyncio.run(self.client.sample(Prompt(), max_tokens=3, temperature=1.0, top_p=0.95,
                                              seed=22, stop=Renderer().get_stop_sequences()))

    def test_raw_ids_parameters_and_endpoint(self):
        with patch("http.client.HTTPConnection") as conn:
            resp = conn.return_value.getresponse.return_value
            resp.status = 200
            resp.read.return_value = json.dumps(fake_response(None)).encode()
            result = self.sample()
            conn.assert_called_once_with("127.0.0.1", 8000, timeout=1800)
            call = conn.return_value.request.call_args
            self.assertEqual(call.args, ("POST", "/v1/completions"))
            payload = json.loads(call.kwargs["body"])
            self.assertEqual(payload["prompt"], Prompt().to_ints())
            self.assertEqual(payload["stop_token_ids"], Renderer().get_stop_sequences())
            self.assertTrue(payload["return_token_ids"])
            self.assertFalse(payload["add_special_tokens"])
            self.assertEqual([payload[k] for k in ("temperature", "top_p", "max_tokens", "seed")], [1, .95, 3, 22])
            self.assertEqual(result.tokens, [15, 16, 200002])
            self.assertEqual(result.stop_reason, "stop")
            self.assertEqual(self.client.limit, 2)
            conn.return_value.close.assert_called_once()

    def test_truncated_answer(self):
        resp = fake_response(None)
        resp["choices"][0].update(token_ids=[21, 22, 23], finish_reason="length")
        with patch.object(self.client, "_post", return_value=resp):
            self.assertEqual(self.sample(), local.Completion([21, 22, 23], "length"))

    def test_refuse_mutated_prompt_or_missing_harmony_boundary(self):
        for changes in [dict(token_ids=None), dict(prompt_token_ids=[9]), dict(token_ids=[21]),
                        dict(token_ids=[200002, 5]), dict(finish_reason="error")]:
            with self.subTest(changes=changes):
                resp = fake_response(None)
                resp["choices"][0].update(changes)
                with patch.object(self.client, "_post", return_value=resp), self.assertRaises(ValueError):
                    self.sample()

    def test_more_than_32_concurrent_requests(self):
        import threading

        barrier = threading.Barrier(33, timeout=10)

        def reply(request):
            barrier.wait()
            return fake_response(request)

        async def batch():
            with patch.dict(os.environ, CT_VLLM_MAX_CONCURRENT="33"):
                client = local.LocalSampler(local.MODEL, 48)
                with patch.object(client, "_post", side_effect=reply):
                    result = await asyncio.gather(*(client.sample(
                        Prompt(), max_tokens=3, temperature=1, top_p=1, seed=i,
                        stop=Renderer().get_stop_sequences()) for i in range(33)))
                    self.assertEqual(len(result), 33)

        asyncio.run(batch())

    def test_retry_preserves_parameters(self):
        with patch.object(self.client, "_post", side_effect=[local.RetryableError(), fake_response(None)]) as post:
            with patch("asyncio.sleep"):
                self.sample()
            self.assertEqual(post.call_args_list[0], post.call_args_list[1])

    def test_no_external_or_adapter_teacher(self):
        with self.assertRaises(ValueError):
            local.LocalSampler("my-adapter", 16)
        with patch.dict(os.environ, CT_VLLM_BASE_URL="http://example.org/v1"), self.assertRaises(ValueError):
            local.LocalSampler(local.MODEL, 16)


@unittest.skipUnless(Path("character_training/distillation").is_dir(), "run in the patched checkout")
class UpstreamTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, CT_VLLM_BASE_URL=local.DEFAULT_URL, CT_VLLM_MAX_CONCURRENT="2"))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.post = self.enterContext(patch.object(local.LocalSampler, "_post", side_effect=fake_response))
        self.a = args_for_test()

    def test_s04_cache_and_resume(self):
        # The upstream eval library imports httpx but its HTTP code is unused by this offline test.
        with patch.dict(sys.modules, {"httpx": types.ModuleType("httpx")}):
            from character_training.distillation import s04_generate_answers as s04
            a = self.a
            a.questions = self.root / "questions.jsonl"
            a.questions.write_text(json.dumps(dict(question_id="demo", question="2+2?")) + "\n")
            a.questions_sha256 = s04.sha256_file(a.questions)
            a.constitutions = [a.arm]
            a.replicate_seeds, a.first_sample_idx = (42, 43), 0
            self.enterContext(patch.object(s04, "parse_args", return_value=a))
            self.enterContext(patch.object(s04, "stage_dir", return_value=self.root))
            self.enterContext(patch.object(s04, "load_tokenizer", return_value=Tokenizer()))
            self.enterContext(patch.object(s04, "load_renderer", return_value=Renderer()))
            s04.main()
            s04.main()
            self.assertEqual(self.post.call_count, 2)
            rows = [json.loads(s) for s in (self.root / "offline/answers.jsonl").read_text().splitlines()]
            self.assertEqual([r["seed"] for r in rows], [42, 43])
            self.assertTrue(all(r["final"] == "4" and r["structurally_valid"] for r in rows))

    def exercise_problem(self, module):
        a = self.a
        a.n_samples, a.first_sample_index, a.max_seq_length = 2, 0, 32768
        a.input = self.root / "input.jsonl"
        a.exec_concurrent, a.sandbox = 1, "docker"
        row = dict(id="id0", subject="math", level="easy", problem="2+2", reference_answer="4",
                   prompt="2+2?", difficulty="medium", entry_point="sum_two")
        a.input.write_text(json.dumps(row) + "\n")
        raw, sft, manifest = (self.root / name for name in ("raw.jsonl", "sft.jsonl", "manifest.json"))
        with patch.object(module, "outputs", return_value=(raw, sft, manifest)), patch.object(
            module, "validate_sft_row"
        ) as validate:
            for _ in range(2):
                asyncio.run(module.generate(a, [row], Renderer()))
            self.assertEqual(validate.call_count, 2)
            self.assertEqual(self.post.call_count, 2)
            self.assertEqual([s["seed"] for s in json.loads(raw.read_text())["samples"]], [42, 43])
            self.assertEqual(json.loads(manifest.read_text())["config"]["backend"], local.BACKEND)
            for line in sft.read_text().splitlines():
                messages = json.loads(line)["messages"]
                self.assertEqual([m["role"] for m in messages], ["user", "assistant"])
                self.assertEqual(messages[1]["content"][0]["type"], "thinking")
            a.seed += 1
            with self.assertRaisesRegex(ValueError, "resume config mismatch"):
                asyncio.run(module.generate(a, [row], Renderer()))

    def test_s15_math_seed_and_resume(self):
        from character_training.distillation import s15_generate_math
        self.exercise_problem(s15_generate_math)

    def test_s16_coding_no_generated_code_execution(self):
        from character_training.distillation import s16_generate_coding
        verdict = dict(correct=True, code_found=True, compiled=True, timeout=False, tests_passed=1, tests_total=1)
        with patch.object(s16_generate_coding, "check", return_value=verdict):
            self.exercise_problem(s16_generate_coding)


if __name__ == "__main__":
    unittest.main()
