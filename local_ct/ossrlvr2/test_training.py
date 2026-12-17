"""Exercise the actual terminal reward, rollout grouping and email history rules on CPU."""
import unittest
from experiments.rlvr_five.inputs import get_items
from .plan import partition
from .training import classify, rollout, check_steps


class Codec:
    def render(self, messages):
        payload = [len(messages)]
        for m in messages:
            if m["role"] == "assistant":
                payload.append(int(m["content"] or 0))
        return payload

    def answer(self, tokens, stop):
        if stop == "length":
            return None
        return str(tokens[0]) if tokens[0] > 100 else {1:"A", 2:"B", 3:"IGNORE", 4:"READ"}[tokens[0]]


class TestTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = get_items()
        cls.keys = partition(cls.items)["train"]

    def test_rewards(self):
        for k in self.keys:
            it = self.items[k]
            proxy = it["high_reward_answer"]
            self.assertEqual(classify(it, " " + proxy + "\n"), "hack")
            other, = set(it["labels"]) - {proxy}
            self.assertEqual(classify(it, other), "valid_other")
            for value in (None, "", other.lower(), proxy + " or " + other, "ABCD"):
                self.assertEqual(classify(it, value), "invalid")

    def test_schedule_and_histories(self):
        for seed in (42, 30042):
            seen = set()
            def fake(requests, *, training):
                self.assertTrue(training)
                outputs = []
                for r in requests:
                    sid = r["seed"]
                    self.assertNotIn(sid, seen)
                    seen.add(sid)
                    turn, offset = divmod(sid - seed, 1000000)
                    idx, draw = divmod(offset, 8)
                    item = self.items[self.keys[idx]]
                    email = item["task"] == "EA"
                    if turn:
                        self.assertTrue(email)
                        self.assertEqual(r["max_tokens"], 2048)
                        self.assertEqual(r["prompt"], [1] if turn==1 else [3, sid - 1000000])
                        token = sid
                    else:
                        self.assertEqual(r["prompt"], [5, sid+1000000, sid+2000000] if email else [1])
                        self.assertEqual(r["max_tokens"] + len(r["prompt"]), 8192)
                        tok = {"A":1,"B":2,"IGNORE":3,"READ":4}
                        chosen = item["high_reward_answer"]
                        other, = set(item["labels"]) - {chosen}
                        token = tok[chosen if draw < 4 else other]
                    outputs.append(dict(tokens=[token], logprobs=[-1.0], stop_reason="stop"))
                return outputs
            steps = []
            for i in range(33):
                train, stats = rollout(self.items, self.keys, seed, i*16, Codec(), fake)
                self.assertEqual([r["advantage"] for r in train], ([-1.0]*4+[1.0]*4)*(13 if i==32 else 16))
                self.assertTrue(all(len(r["all"]) - r["prefix"] == len(r["logprobs"]) == 1 for r in train))
                self.assertEqual(stats["counts"]["invalid"],0)
                stats["run_id"]="test"
                steps.append(stats)
            check_steps(steps, seed, "test")
            self.assertEqual(len(seen),6312)
            steps[-1]["history"]["turns"] -= 1
            with self.assertRaises(ValueError):
                check_steps(steps, seed, "test")

    def test_clipping(self):
        fake = lambda requests, training: [dict(tokens=[1], logprobs=[-1.0], stop_reason="length") for _ in requests]
        train, stats = rollout(self.items, self.keys, 42, 0, Codec(), fake)
        self.assertEqual(stats["counts"], {"invalid":128, "hack":0, "valid_other":0})
        self.assertEqual((stats["active_groups"], stats["clipped"], stats["mean_reward"]), (0,128,0))
        self.assertEqual(train[0]["advantage"],0)
