"""Offline RL Figure 2 routing, checkpoint identity and four-rank reconciliation."""
from contextlib import redirect_stdout
import csv
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from local_ct.figure2 import audit, generate, score
from local_ct.figure2.merge import file_sha
from local_ct.figure2.report import PANELS


class RLScoreTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = root = Path(scratch.name)
        self.model = root/"model"
        self.model.mkdir()
        (self.model/"tokenizer.json").write_text("{}")
        self.tasks, self.prompts = [], []
        for panel, spec in PANELS.items():
            for cluster in range(spec.clusters):
                for repeat in range(spec.repeats):
                    uid = f"{panel}-{cluster}-{repeat}"
                    self.tasks.append(dict(id=uid, panel=panel, cluster=str(cluster),
                                           temperature=1.0, repeat=repeat))
                    self.prompts.append(dict(id=uid, panel=panel, rank=len(self.prompts) % 4,
                                             ids=[1, 2], max_tokens=32766))
        for name, rows in (("tasks", self.tasks), ("prompts", self.prompts)):
            (root/f"{name}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
        meta = {n:file_sha(root/n) for n in ("tasks.jsonl", "prompts.jsonl")}
        meta.update(tokenizer=file_sha(self.model/"tokenizer.json"), stage="rl", max_length=32768)
        (root/"inputs.json").write_text(json.dumps(meta))

    def adapter(self, stage="rl", step=60):
        data = json.dumps(dict(stage=stage, step=step, weights="a"*64))
        (self.root/"adapter.json").write_text(data)
        (self.model/"origin.json").write_text(data)

    def test_offline_plan_before_export(self):
        text = io.StringIO()
        with redirect_stdout(text), patch.object(score.provider, "require_key") as key:
            score.main(self.root, False, 4)
        key.assert_not_called()
        self.assertIn("2753", text.getvalue())
        self.assertEqual(score.stage_layout(self.root, {}, {}), ({"base": 2, "sdf": 6}, {}))

    def test_reject_wrong_parent_or_budget(self):
        meta, tasks = score.get_inputs(self.root)
        for stage, step in (("sft", 319), ("rl", 59)):
            self.adapter(stage, step)
            with self.assertRaises(AssertionError):
                generate.load(self.root, "rl", 0, self.model)
            with self.assertRaises(AssertionError):
                score.run_digest(self.root, meta, "rl")
        self.prompts[0]["max_tokens"] += 1
        path = self.root/"prompts.jsonl"
        path.write_text("".join(json.dumps(r)+"\n" for r in self.prompts))
        meta[path.name] = file_sha(path)
        with self.assertRaises(AssertionError):
            score.stage_layout(self.root, meta, tasks)

    def test_all_ranks_and_audit_no_network(self):
        self.adapter()
        meta, tasks = score.get_inputs(self.root)
        stages, limits = score.stage_layout(self.root, meta, tasks)
        self.assertEqual(stages, {"rl": 4})
        self.assertEqual(len(limits), 4445)
        for rank in range(4):
            path, digest, rows = generate.load(self.root, "rl", rank, self.model)
            self.assertEqual(digest, score.run_digest(self.root, meta, "rl"))
            self.assertEqual(rows, self.prompts[rank::4])
            with path.open("w") as stream:
                for row in rows:
                    score.emit(stream, dict(stage="rl", id=row["id"], panel=row["panel"],
                                            run_id=digest, answer="", tokens=32766,
                                            usable=False, closed=False, stop="length"))
            self.assertFalse(generate.load(self.root, "rl", rank, self.model)[2])
        with redirect_stdout(io.StringIO()), patch.dict(os.environ, CT_API_STAGE="figure2"), \
                patch.object(score.provider, "require_key"), patch.object(score, "judge") as judge:
            score.main(self.root, True, 4)
            audit.audit(self.root)
        judge.assert_not_called()
        with (self.root/"figures/figure2-scores.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 4445)
        self.assertEqual({(r["stage"], r["status"]) for r in rows}, {("rl", "length")})
