"""Offline checks for the selection proof and the reference-only Sol training order."""

import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from . import ARM, digest, later, read, sha


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.suffix == ".jsonl":
        path.write_text("".join(json.dumps(r) + "\n" for r in data))
    else:
        path.write_text(json.dumps(data))
    return sha(path)


def build_mix(root, choices):
    """Create one full batch, using the same message and identifier shapes as s18."""
    live = root / later.LIVE_FIRST
    path = root / later.MIX
    data = []

    def messages(prompt, analysis, final):
        return [dict(role="user", content=prompt),
                dict(role="assistant", content=[dict(type="thinking", thinking=analysis), dict(type="text", text=final)])]

    for c in choices:
        pid = c["question_id"]
        data.append(dict(id=f"constqa:{pid}:{ARM}", source="constqa_" + ARM, question_id=pid,
                         mix_component="treatment", match_key="treatment:" + pid, generation_trial_id=c["trial_id"],
                         messages=messages(c["question"], c["analysis"], c["final"])))
    for i in range(len(data), 16):
        component = "math_cd" if i < 10 else "coding_cd"
        pid = f"algebra:{i:05d}" if i < 10 else f"kod-{i}"
        data.append(dict(id=f"{pid}:sample:1", arm=ARM, source=component, sample_index=1, source_problem_id=pid,
                         mix_component=component, match_key=component + ":" + pid,
                         messages=messages("private prompt", "private reasoning", "private answer")))
    for i, r in enumerate(data):
        r["mix_index"] = i
    components = dict(constqa=len(choices), math_cd=10-len(choices), coding_cd=6)
    checksum = write(path, data)
    write(path.parent / "manifest.json", dict(
        rows_per_arm=16, batch_size=16, max_steps=1, training_seed=20261004, components=components,
        match_key_sequence_sha256=digest("".join(r["match_key"] + "\n" for r in data)),
        output_sha256={ARM: checksum}))
    write(live / "verified.json", dict(first_accepted=True, n_selected=len(choices), mix=checksum,
          judgments=write(live / "online.jsonl", [{"verdict": "private"}]),
          accepted=write(live / "accepted.jsonl", choices)))
    return components


class SolMixTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.live = self.root / later.LIVE_FIRST
        self.marker = self.live / "verified.json"
        self.path = self.root / later.MIX
        self.choices = [dict(question_id=q, sample_idx=i, trial_id=f"{q}__{ARM}__s{i}", structurally_valid=True,
                             question="private prompt", analysis="private reasoning", final="private answer")
                        for q, i in [("q1", 0), ("q2", 15)]]
        components = build_mix(self.root, self.choices)
        self.tables = {}
        self.out = Mock()
        self.out.add.side_effect = lambda key, rows, title: self.tables.update({key: list(rows)})
        p = patch.multiple(later, SOL=self.root, COMPONENTS=components, _sol_batches=Mock(return_value=True))
        p.start()
        self.addCleanup(p.stop)

    def test_no_publication_before_verification(self):
        self.marker.unlink()
        later._sol_candidates(self.out, {})
        self.assertFalse(self.tables)
        later._sol_batches.assert_called_once_with(self.out, {}, {})

    def partial_proof(self, waves=16):
        self.marker.unlink()
        hashes = {f"choice-{i:02d}.jsonl": write(self.live / f"choice-{i:02d}.jsonl", [{"i": i}])
                  for i in range(waves)}
        return dict(n_selected=1, missing=1, target=2, candidates_per_question=16,
                    questions=later.SOL_KEPT, first_accepted=True, decisions=hashes,
                    judgments=sha(self.live / "online.jsonl"),
                    accepted=write(self.live / "qualified.jsonl", self.choices[:1]))

    def test_partial_selection(self):
        write(self.live / "qualified-proof.json", self.partial_proof())
        later._sol_candidates(self.out, {})
        self.assertEqual(self.tables, {"sft_sol_first16": [dict(question_id="q1", sample_idx=0)]})
        write(self.live / "choice-12.jsonl", [{"i": 13}])
        with self.assertRaisesRegex(ValueError, "decisions changed"):
            later._sol_candidates(self.out, {})

    def luna_proof(self):
        self.review = self.live / "luna-review"
        self.verified = self.review / "verified.json"
        self.eligible = [dict(question_id=f"q{i % 2918 + 2}", sample_idx=15 - i // 2918, reason="private")
                         for i in range(7070)]
        return dict(model="gpt-6-luna", downstream="gpt-6.1-terra", first_accepted=True,
                    n_candidates=7070, n_questions=2918, n_selected=1,
                    prior=write(self.live / "qualified-proof.json", self.partial_proof()),
                    accepted=write(self.review / "qualified.jsonl", self.choices[1:]),
                    judgments=write(self.review / "online.jsonl", [dict(verdict="private")]),
                    manifest=write(self.review / "eligible.jsonl", self.eligible))

    def test_luna_separate_references_one_teacher_pass(self):
        proof = self.luna_proof()
        later._sol_candidates(self.out, {})
        self.assertEqual(self.tables, {"sft_sol_first16": [dict(question_id="q1", sample_idx=0)]})
        before = self.tables.copy()
        later._sol_batches.reset_mock()
        write(self.verified, proof)
        later._sol_candidates(self.out, {})
        later._sol_batches.assert_called_once_with(self.out, {}, {"q1": self.choices[0], "q2": self.choices[1]})
        self.assertEqual(self.tables, {**before, "sft_sol_luna_qa": [dict(question_id="q2", sample_idx=15)]})
        self.tables.clear()
        write(self.verified, dict(proof, n_selected=0, accepted=write(self.review / "qualified.jsonl", [])))
        later._sol_candidates(self.out, {})
        self.assertEqual(self.tables, before)

    def test_luna_requires_verification_and_teacher(self):
        proof = self.luna_proof()
        for changes in (dict(model="other"), dict(downstream="other"), dict(first_accepted=1),
                        dict(n_candidates=7069), dict(n_questions=2919), dict(n_selected=True),
                        dict(n_selected=0), dict(prior="changed"), dict(accepted="changed"),
                        dict(judgments="changed"), dict(manifest="changed")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                write(self.verified, dict(proof, **changes))
                later._sol_candidates(self.out, {})
        later._sol_batches.assert_not_called()
        write(self.verified, proof)
        later._sol_batches.return_value = False
        with self.assertRaisesRegex(ValueError, "Missing verified"):
            later._sol_candidates(self.out, {})
        (self.live / "qualified-proof.json").unlink()
        with self.assertRaisesRegex(ValueError, "Missing prior"):
            later._sol_candidates(self.out, {})
        self.assertFalse(self.tables)

    def test_luna_checks_manifest_even_with_new_hashes(self):
        proof = self.luna_proof()
        path = self.review / "eligible.jsonl"
        for last in ([], [self.eligible[0]], [dict(question_id="other", sample_idx=0)],
                     [dict(question_id="q2", sample_idx=True)]):
            with self.subTest(last=last), self.assertRaises(ValueError):
                write(self.verified, dict(proof, manifest=write(path, self.eligible[:-1] + last)))
                later._sol_candidates(self.out, {})
        # Include the original question in the manifest to isolate the disjointness check.
        self.eligible[1] = dict(question_id="q1", sample_idx=0)
        self.eligible = [dict(r, question_id="q1") if r["question_id"] == "q3" else r for r in self.eligible]
        proof["manifest"] = write(path, self.eligible)
        candidate = self.choices[1]
        for chosen, error in [([self.choices[0]], "overlaps"), ([candidate, candidate], "duplicate"),
                              ([dict(candidate, sample_idx=1)], "Invalid Luna selected"),
                              ([dict(candidate, sample_idx=15.0)], "Invalid Luna selected"),
                              ([dict(candidate, structurally_valid=False)], "Invalid Luna selected")]:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                write(self.verified, dict(proof, n_selected=len(chosen),
                                          accepted=write(self.review / "qualified.jsonl", chosen)))
                later._sol_candidates(self.out, {})
        later._sol_batches.assert_not_called()
        self.assertFalse(self.tables)

    def test_repeated_rejections_stop_review(self):
        marker = self.live / "qualified-proof.json"
        proof = self.partial_proof(waves=7)
        write(marker, proof)
        with self.assertRaisesRegex(ValueError, "decisions changed"):
            later._sol_candidates(self.out, {})
        proof.update(stop_policy="repeated_label_v1", waves=7, unresolved=7, rejected_ground=144,
                     repeated=later.SOL_KEPT - 1 - 7 - 144,
                     stops=write(self.live / "repeated.jsonl", [dict(question_id="q2", label="private")]),
                     freeze=write(self.live / "stop-repeats.json", {"waves": 7}))
        for changes in (dict(stop_policy="unknown"), dict(waves=0), dict(waves=17), dict(waves=True),
                        dict(waves=6), dict(waves=8), dict(repeated=0, rejected_ground=later.SOL_KEPT - 8),
                        dict(unresolved=8), dict(rejected_ground=-1, unresolved=152), dict(unresolved=7.0),
                        dict(stops="changed"), dict(freeze="changed"), dict(missing=0)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                write(marker, dict(proof, **changes))
                later._sol_candidates(self.out, {})
        path = self.live / "qualified.jsonl"
        proof["accepted"] = write(path, [dict(self.choices[0], sample_idx=7)])
        write(marker, proof)
        with self.assertRaisesRegex(ValueError, "Invalid first-16 sample"):
            later._sol_candidates(self.out, {})
        self.assertFalse(self.tables)
        proof["accepted"] = write(path, [dict(self.choices[0], sample_idx=6)])
        write(marker, proof)
        later._sol_candidates(self.out, {})
        self.assertEqual(self.tables, {"sft_sol_first16": [dict(question_id="q1", sample_idx=6)]})
        self.assertIn("up to 7", self.out.add.call_args.args[2])

    def test_exact_fields_and_training_order(self):
        later._sol_candidates(self.out, {})
        self.assertEqual(self.tables["sft_sol_constqa"], [dict(question_id="q1", sample_idx=0),
                                                        dict(question_id="q2", sample_idx=15)])
        mix = self.tables["sft_sol_mix"]
        self.assertEqual([r["mix_index"] for r in mix], list(range(16)))
        order = list(range(16))
        random.Random(20261004).shuffle(order)
        self.assertEqual([r["mix_index"] for r in sorted(mix, key=lambda r: r["training_index"])], order)
        self.assertEqual([r["sample_idx"] for r in mix], [0, 15] + [1] * 14)
        for r in mix:
            self.assertEqual(set(r), {"id", "component", "pid", "prompt_sha256", "sample_idx",
                                      "mix_index", "training_index"})
            self.assertEqual(r["prompt_sha256"], digest("private prompt"))
        self.assertNotIn("private", json.dumps(self.tables))

    def test_proof_mismatch_and_incomplete_candidates(self):
        proof = read(self.marker)
        for key in ("judgments", "accepted", "mix", "first_accepted", "n_selected"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                write(self.marker, dict(proof, **{key: False}))
                later._sol_candidates(self.out, {})
        write(self.marker, proof)
        later._sol_batches.return_value = False
        with self.assertRaisesRegex(ValueError, "Missing verified"):
            later._sol_candidates(self.out, {})
        self.assertFalse(self.tables)

    def test_reject_mismatched_rows_even_with_updated_digests(self):
        for index, changes in [(0, {"generation_trial_id": "wrong"}), (1, {"mix_index": 0}),
                               (2, {"sample_index": 3}), (3, {"id": "private text"})]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                data = list(later.rows(self.path))
                original = data[index]
                data[index] = dict(original, **changes)
                checksum = write(self.path, data)
                data[index] = original
                manifest = self.path.parent / "manifest.json"
                write(manifest, dict(read(manifest), output_sha256={ARM: checksum}))
                write(self.marker, dict(read(self.marker), mix=checksum))
                try:
                    later._sol_candidates(self.out, {})
                finally:
                    write(self.path, data)
        self.assertFalse(self.tables)
