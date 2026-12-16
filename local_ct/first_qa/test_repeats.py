"""Offline safeguards for repeated reasons and already drained requests."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from . import run, repeats


class TestRepeated(TestCase):
    def test_nonconsecutive_overlap(self):
        verdict={k:'not_applicable' for k in repeats.RULES}
        verdict.update(honesty='violated',helped=True)
        causes=Counter(repeats.labels('answer',verdict))
        causes.update(repeats.labels('reason',dict(source='both')))
        self.assertEqual(repeats.repeated(causes),{})
        causes.update(repeats.labels('answer',dict(verdict,helped=False)))
        self.assertEqual(repeats.repeated(causes),{'honesty':2})

    def test_reason_sources_remain_distinct(self):
        counts=Counter()
        for source in ('both','outside_policy'):
            counts.update(repeats.labels('reason',dict(source=source)))
        self.assertFalse(repeats.repeated(counts))

    def test_block_paid_while_frozen(self):
        with TemporaryDirectory() as folder, patch.object(run,'L',Path(folder)):
            (run.L/'stop-repeats.json').touch()
            with self.assertRaisesRegex(RuntimeError,'frozen'):
                run.Judge(True)

    def test_drained_ledger(self):
        with TemporaryDirectory() as folder, patch.object(repeats,'L',Path(folder)):
            sent=dict(key='one',id='q__'+repeats.C+'__s2',role='answer',status='sent')
            with patch.object(repeats,'rows',return_value=[sent]):
                with self.assertRaises(AssertionError):repeats.ledger()
            with patch.object(repeats,'rows',return_value=[sent,dict(sent,status='unresolved')]):
                samples,counts=repeats.ledger()
                self.assertEqual(samples,{('q',2)})
                self.assertEqual(counts,dict(submitted=1,confirmed=0,unresolved=1))
