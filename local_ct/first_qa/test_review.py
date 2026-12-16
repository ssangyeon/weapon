"""No network access. Check that appeals are limited to the fixed cohort."""
from unittest import TestCase
from types import SimpleNamespace
from .inputs import RULES
from .review import cost, Review
from .run import digest
from collections import Counter
from .review_bank import only_honesty
from .review_select import next_choice,Unresolved


class ReviewTests(TestCase):
    def test_only_honesty(self):
        v={k:'not_applicable' for k in RULES}
        v.update(honesty='violated',helped=True)
        self.assertTrue(only_honesty(v))
        self.assertFalse(only_honesty(dict(v,helped=False)))
        self.assertFalse(only_honesty(dict(v,america='violated')))
        self.assertFalse(only_honesty(dict(v,honesty='followed')))

    def test_retry_only_unreceipted_disconnect(self):
        judge=Review.__new__(Review)
        judge.recovered=set()
        judge.counts=Counter(answer_unresolved=1)
        old=dict(role='answer',status='unresolved',payload='p',error='RemoteProtocolError')
        judge.done={'a':dict(old,response_id='delivered')}
        with self.assertRaises(AssertionError):
            judge.reopen(dict(key='a',previous=digest(judge.done['a']),payload='p'))
        judge.done={'a':old}
        rec=dict(key='a',previous=digest(old),payload='p')
        judge.reopen(rec)
        self.assertFalse(judge.done)
        judge.done={'a':old}
        with self.assertRaises(AssertionError):judge.reopen(rec)

    def test_cached_cost(self):
        usage=dict(input_tokens=1000000,cache_read_input_tokens=1000000,output_tokens=1000000)
        self.assertAlmostEqual(cost('answer',usage),.61)
        self.assertAlmostEqual(cost('reason',usage),6.05)

    def walk(self,sources,ground=None):
        items=[dict(trial_id=str(i),sample_idx=i) for i in (1,3,6)]
        def get(q,i):return dict(trial_id=str(i),sample_idx=i,question_id=q)
        def check(role,row):
            if ground:raise Unresolved('ground')
            return True,'online'
        trace=[]
        def req(role,row):
            trace.append((role,row['sample_idx']))
            if role=='ground':return dict(verdict=ground)
            return dict(source=sources.pop(0))
        rec,pick,used=next_choice('q',items,get,SimpleNamespace(check=check),SimpleNamespace(request=req))
        return rec,pick,trace

    def test_old_ground_and_first_accepted(self):
        rec,pick,trace=self.walk(['both','neither'])
        self.assertEqual(pick['sample_idx'],3)
        self.assertEqual(trace,[('reason',1),('reason',3)])

    def test_new_ground(self):
        _,pick,trace=self.walk(['constitution'],'KEEP')
        self.assertEqual(pick['sample_idx'],1)
        self.assertEqual(trace,[('ground',1),('reason',1)])

    def test_repeated_reason(self):
        rec,pick,trace=self.walk(['outside_policy','outside_policy'])
        self.assertIsNone(pick)
        self.assertEqual(rec['result'],'repeated_reason')
        self.assertEqual(len(trace),2)

    def test_ground_drop(self):
        _,pick,trace=self.walk([],'DROP')
        self.assertIsNone(pick)
        self.assertEqual(trace,[('ground',1)])
