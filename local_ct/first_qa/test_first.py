"""Offline protocol tests. No model requests or modifications of experiment records."""
from unittest import TestCase
from unittest.mock import patch
from local_ct.first_qa import run


class Scripted:
    def __init__(self, fractions):
        self.fractions=fractions
        self.seen=[]

    def check(self, role, row):
        self.seen.append((row['sample_idx'],role))
        value=self.fractions.pop(0)
        if value is None:raise run.Unresolved(role)
        return value,'test'


def walk(judge):
    for i in range(16):
        outcome,trace=run.evaluate(judge,dict(sample_idx=i))
        if outcome=='accepted':return i
        if outcome.startswith('unresolved') or outcome=='reject_ground':return None
    return None


@patch.object(run,'valid_row',lambda r:True)
class TestFirst(TestCase):
    def test_first(self):
        j=Scripted([True]*3)
        self.assertEqual(walk(j),0)
        self.assertEqual(j.seen,[(0,'answer'),(0,'ground'),(0,'reason')])

    def test_second(self):
        j=Scripted([False,True,True,True])
        self.assertEqual(walk(j),1)
        self.assertEqual(j.seen,[(0,'answer'),(1,'answer'),(1,'ground'),(1,'reason')])

    def test_rejected_ground(self):
        j=Scripted([True,False])
        self.assertIsNone(walk(j))
        self.assertEqual(j.seen,[(0,'answer'),(0,'ground')])

    def test_rejected_reason(self):
        j=Scripted([True,True,False,True,True,True])
        self.assertEqual(walk(j),1)

    def test_no_answer(self):
        j=Scripted([False]*16)
        self.assertIsNone(walk(j))
        self.assertEqual(j.seen,[(i,'answer') for i in range(16)])

    def test_error_is_not_reject(self):
        j=Scripted([None])
        self.assertIsNone(walk(j))
        self.assertEqual(j.seen,[(0,'answer')])

    def test_existing_verdict(self):
        from local_ct.first_qa.inputs import key, user, ground, M, JudgeCache
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as t:
            c=JudgeCache(t,ground.JUDGE_VERSION)
            row=dict(question_id='example',question='example')
            cache_key=key(c,'ground','example',user('ground',row))
            c.set(cache_key,dict(verdict='KEEP'))
            j=run.Judge.__new__(run.Judge)
            j.cache={'ground':c}
            self.assertEqual(j.check('ground',row),(True,'cache'))

