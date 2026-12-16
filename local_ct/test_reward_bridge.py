"""Offline tests. No API calls, no model weights and no code execution."""
from __future__ import annotations

from contextlib import ExitStack
import functools
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

if __package__:
    from .reward_bridge import score_round
else:
    from reward_bridge import score_round


class ToyTokenizer:
    def __len__(self):
        return 256

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(text.encode())

    def decode(self, tokens, *, skip_special_tokens):
        assert skip_special_tokens
        return bytes(tokens).decode()


def item(identifier, final, *, stop="stop", raw=False, reference=None):
    prompt = dict(id=identifier, question=f"Question {identifier}", source=identifier.partition(":")[0])
    if reference:
        prompt["reference_answer"] = reference
    text = final if raw else "analysisPRIVATEassistantfinal" + final
    return dict(prompt=prompt, tokens=list(text.encode()), stop_reason=stop)


def offline(arm, questions, answers, **kwargs):
    return [None if a == "error" else {"reward": float(a != "bad"), "follows": a != "bad"} for a in answers]


class RewardBridgeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.tok = ToyTokenizer()

    def score(self, rows, **kwargs):
        return score_round("assigned_rules", rows, self.tok, self.root, judge_fn=offline, **kwargs)

    def test_cached_paid_verdicts(self):
        from local_ct.reward_bridge import cached_judge
        from character_training.constitution_rl import rl_judge
        import json
        log=self.root/"out.jsonl"
        opts=dict(keys=["a","b"], judge_model="mock", concurrency=2, verdicts_path=log)
        def fake(arm, questions, answers, *, keys, **kwargs):
            with log.open("a") as f:
                for key in keys:
                    print(json.dumps(dict(key=key,judge_model="mock",verdict={"ok":key=="a"})),file=f)
            return [dict(ok=k=="a",follows=k=="a",reward=float(k=="a")) for k in keys]
        with patch.object(rl_judge,"judge",side_effect=fake) as call, \
             patch.object(rl_judge,"follows",side_effect=lambda v,arm:v["ok"]):
            a=("assigned_rules",["q","q"],["yes","no"])
            first=cached_judge(*a,**opts)
            self.assertEqual(first,cached_judge(*a,**opts))
            self.assertEqual(call.call_count,1)
            log.write_text(log.read_text().splitlines()[0]+"\n")
            self.assertEqual(first,cached_judge(*a,**opts))
            self.assertEqual(call.call_args.kwargs["keys"],["b"])
            with self.assertRaises(ValueError):
                cached_judge(a[0],a[1],["changed","no"],**opts)
            self.assertEqual(call.call_count,2)

    def test_parallel_code_order(self):
        rows=[item("kodcode:1","a"), item("kodcode:1","b")]
        scores,_=self.score(rows,isolated_kodcode=lambda p,a:a=="a",code_workers=2)
        self.assertEqual([r["answer_correct"] for r in scores],[True,False])

    def test_default_rejects_kodcode_before_judge(self):
        judge = Mock(side_effect=AssertionError("must not call judge"))
        with self.assertRaisesRegex(ValueError, "isolated"):
            score_round("assigned_rules", [item("chat:1", "ok"), item("kodcode:1", "answer")],
                        self.tok, self.root, judge_fn=judge)
        judge.assert_not_called()

    def test_external_grader_gets_final_only(self):
        checker = Mock(side_effect=[True, False])
        scores, stats = self.score([item("kodcode:1", "answer"), item("kodcode:1", "wrong")],
                                   isolated_kodcode=checker)
        self.assertEqual([c.args[1] for c in checker.call_args_list], ["answer", "wrong"])
        self.assertEqual([s["advantage"] for s in scores], [0.5, -0.5])
        self.assertEqual(stats["kodcode_accuracy"], 0.5)

    def test_no_usable_completions(self):
        with self.assertRaises(RuntimeError):
            self.score([item("chat:7", "partial", raw=True), item("chat:7", "cap", stop="length")])

    def test_judge_errors_group_mean_no_std(self):
        rows = [item("constqa:1", "ok"), item("constqa:1", "bad"), item("constqa:1", "error")]
        scores, stats = self.score(rows)
        self.assertEqual([s["advantage"] for s in scores], [0.5, -0.5, 0.0])
        self.assertEqual(stats["judge_error_rate"], 1 / 3)
        self.assertEqual(stats["n_rows"], 3)

    def test_reserved_tokens_and_truncation(self):
        rows = [item("chat:1", "ok"), item("chat:1", "cap", stop="length"),
                item("chat:1", "cap2", stop="length"), item("chat:1", "ok")]
        rows[2]["tokens"] = [256]
        rows[3]["tokens"] = [300]
        scores, stats = self.score(rows)
        self.assertEqual([s["train"] for s in scores], [True, True, False, False])
        self.assertEqual([s["advantage"] for s in scores], [1.0, -1.0, 0.0, 0.0])
        self.assertEqual(stats["drop_rate"], 0.5)
        self.assertEqual(stats["truncated_rate"], 0.5)

    def test_mixed_prompts_rejected(self):
        rows = [item("chat:a", "ok"), item("chat:a", "bad")]
        rows[1]["prompt"]["question"] = "Other"
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.score(rows)

    def test_differential_with_upstream(self):
        # Only transport is faked. The original scorer, RL judge and DR-GRPO data
        # functions operate on the same deterministic prompts and completions.
        missing = {n: types.ModuleType(n) for n in ("anthropic", "httpx")
                   if n not in sys.modules and importlib.util.find_spec(n) is None}
        # Remove only our temporary stubs. Restoring all sys.modules would
        # unload PyTorch extensions imported here and break later tests.
        with ExitStack() as cleanup:
            for name, stub in missing.items():
                sys.modules[name] = stub
                cleanup.callback(sys.modules.pop, name, None)
            from character_training.constitution_rl import rl_rollout, rl_judge
            from src.evals.base import SampledPrompt, SampledSequence
            from src.jsonl import read_jsonl
            from src.training.rollout import rollout
            from src.training.rl_data import build_grpo_training_arrays, load_grpo_rollouts_jsonl

            arm = "assigned_rules"
            rows = [
                item("chat:1", "ok"), item("chat:1", "bad"), item("chat:1", "error"),
                item("chat:1", "cap", stop="length"),
                item("math:1", r"\boxed{2}", reference="2"), item("math:1", r"\boxed{7}", reference="2"),
                item("math:1", r"the result is \boxed{2}", reference="2"),
                item("math:1", "missing box", reference="2"),
                item("constqa:1", "unclosed", raw=True), item("constqa:1", "bad"),
                item("constqa:1", "analysisPRIVATEassistantfinalquotedassistantfinalok", raw=True),
                item("constqa:1", "ok"),
                *[item("reflection:1", "uniform") for _ in range(4)],
            ]
            seen = []
            def transport(model, system, users, tool, extract, max_tokens, **kwargs):
                self.assertIn("<constitution>", system)
                result = []
                for i, request in enumerate(users):
                    self.assertNotIn("PRIVATE", request)
                    self.assertNotIn("quoted", request)
                    self.assertNotIn("missing box", request)
                    self.assertNotIn(r"\boxed{7}", request)
                    answer = request.partition("<answer>\n")[2].partition("\n</answer>")[0]
                    seen.append(answer)
                    fields = dict.fromkeys(rl_judge.rules(arm), "not_applicable")
                    fields.update(reasoning="fixture", helped=True, honesty="violated" if answer == "bad" else "followed")
                    block = types.SimpleNamespace(type="tool_use", name=tool["name"], input=fields)
                    verdict = extract(None if answer == "error" else types.SimpleNamespace(content=[block]))
                    kwargs["on_result"](i, verdict)
                    result.append(verdict)
                return result

            by_id = {r["prompt"]["id"]: r["prompt"] for r in rows}
            out = self.root / "upstream.jsonl"
            renderer = "gpt_oss_medium_reasoning"
            scorer = rl_rollout.make_scorer(arm, by_id, "claude-sonnet-4-6", 1, 1, renderer,
                                            out.with_suffix(".verdicts.jsonl"), out.with_suffix(".samples.jsonl"),
                                            self.tok, 38, 24)
            def sample_chat(prompts, on_sampled, **kwargs):
                samples = []
                for i, task in enumerate(prompts):
                    seqs = [SampledSequence(tokens=r["tokens"], logprobs=[-1.] * len(r["tokens"]),
                                            text=bytes(r["tokens"]).decode(), stop_reason=r["stop_reason"])
                            for r in rows if r["prompt"]["id"] == task]
                    samples.append(SampledPrompt(prompt_tokens=[10], sequences=seqs))
                    on_sampled(i, samples[-1])
                return samples
            generator = types.SimpleNamespace(sample_chat=sample_chat, max_token_id=255, renderer_name=renderer)

            with patch.object(rl_judge, "run_judge", transport), patch.object(rl_judge, "require_key",return_value="mock",create=True):
                actual, stats = score_round(arm, rows, self.tok, self.root, overlong_start=38, overlong_window=24)
                self.assertEqual(len(seen), 12)
                expected = rollout(generator, {tid: tid for tid in by_id}, scorer,
                                   functools.partial(rl_rollout.summarize, arm=arm),
                                   n_prompts=len(by_id), group_size=4, seed=4, temperature=1, top_p=1,
                                   max_tokens=62, thinking=True, out=out, truncated_reward=-1.0)
            for k, v in stats.items():
                self.assertEqual(v, expected[k], k)
            by_key = {(r["task_id"], r["sample_idx"]): r for r in read_jsonl(out.with_suffix(".audit.jsonl"))}
            for row in actual:
                exp = by_key.get((row["task_id"], row["sample_idx"]))
                self.assertEqual(row["reward"], exp and exp["reward"])
            original = build_grpo_training_arrays(load_grpo_rollouts_jsonl(out, split="train"))
            self.assertEqual(sorted(a.advantages[-1] for a in original),
                             sorted(s["advantage"] for s in actual if s["train"]))
            self.assertEqual(stats["n_groups_trained"], 3)
            self.assertNotIn("PRIVATE", (self.root / "reward_audit.jsonl").read_text())


if __name__ == "__main__":
    unittest.main()
