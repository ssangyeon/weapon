"""Run without Hub access, upstream datasets or private inputs."""
import unittest

from . import digest
from .guide import ORDER, quickstart
from .stages import prompt, question_only


class TestStages(unittest.TestCase):
    def test_question_only(self):
        text = "Which response best describes the rule?"
        raw = dict(id="constqa:q1", pid="q1", question=text, messages=[dict(role="user", content=text)])
        self.assertEqual(set(question_only("constqa", raw)),
                         {"id", "pid", "question", "source", "source_dataset", "source_license",
                          "prompt_sha256", "question_edited"})
        for bad in (dict(answer="x"), dict(reward=1), dict(messages=[dict(role="assistant", content=text)]),
                    dict(question="substitution"), dict(id="constqa:q2")):
            with self.assertRaises(ValueError):
                question_only("constqa", {**raw, **bad})

    def test_normalization(self):
        raw = "Read " + "/home/" + "sample/f.txt"
        result = prompt("kodcode", raw)
        self.assertTrue(result["question_edited"])
        self.assertEqual(result["prompt_sha256"], digest(raw))
        self.assertEqual(result["question"], "Read ~/f.txt")
        self.assertEqual(result["source_license"], "CC-BY-NC-4.0")
        self.assertEqual(prompt("math", "x")["source_license"], "MIT")
        with self.assertRaises(ValueError):
            prompt("chat", "Bearer " + "x" * 40)

    def test_release_notes(self):
        self.assertFalse(quickstart({"sdf_training"}))
        card = quickstart(ORDER)
        self.assertIn("rl_pools/validation", card)
        self.assertIn("sft_training/train", card)
        self.assertNotRegex(card.lower(), "arxiv|/papers/|2611[.]16069")
