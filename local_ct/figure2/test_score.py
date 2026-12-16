"""Offline journal, repeatability and aggregate checks. All API calls are mocked."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from local_ct.figure2 import score
from local_ct.figure2.tasks import build_tasks
from local_ct.figure2.report import summarize_clusters


class JournalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)/"journal"
        self.task = build_tasks("a")[0]
        self.g = dict(id=self.task["id"],stage="base",answer="Option one.",tokens=3,usable=True,stop="stop")

    def run_one(self):
        j = score.Journal(self.path)
        try:
            return score.score_one(j,self.task,self.g)
        finally:
            j.stream.close()

    @patch.object(score, "judge")
    def test_restart(self,m):
        m.return_value=dict(score=1.,verdict="option_1",response_id="ok",
                            usage={"input_tokens":100,"output_tokens":30})
        r=self.run_one()
        self.assertEqual(self.run_one(),r)
        self.assertEqual(m.call_count,1)
        self.assertEqual(score.tally([r])["estimated_usd"],.00025)
        self.g["answer"]="Different answer."
        with self.assertRaises(RuntimeError): self.run_one()

    @patch.object(score,"judge",side_effect=RuntimeError("interrupted"))
    def test_pending(self,m):
        with self.assertRaises(RuntimeError): self.run_one()
        self.assertEqual(self.run_one()["status"],"unconfirmed")
        self.assertEqual(m.call_count,1)

    @patch.object(score,"judge")
    def test_truncated(self,m):
        self.g.update(stop="length",usable=False,answer="")
        self.assertIsNone(self.run_one()["score"])
        m.assert_not_called()

    def test_interval(self):
        from src.evals.base import clustered_ci
        for n in [36,60,1073,198,300]:
            values = [(i%4)/3 for i in range(n)]
            for left,right in zip(summarize_clusters(values),clustered_ci(values),strict=True):
                self.assertAlmostEqual(left,right,places=9)
