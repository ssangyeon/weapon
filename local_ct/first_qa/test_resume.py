"""Synthetic non-billing checks for the bounded Terra continuation."""
from unittest import TestCase
from unittest.mock import patch
from .resume import visit,process
from .resume_bank import Terra,starting_sample
from .inputs import RULES,M


class Fake:
    def __init__(self,approvals):
        self.approvals=approvals
        self.calls=[]
        self.costs={}

    def request(self,role,row):
        idx=row['sample_idx']
        self.calls.append((idx,role))
        if role=='answer':
            flags={rule:'not_applicable' for rule in RULES}
            return dict(flags,helped=idx in self.approvals)
        if role=='ground':return dict(verdict='KEEP')
        return dict(source='constitution')


def sample(q,i):
    return dict(question_id=q,sample_idx=i,trial_id=str(i))


@patch('local_ct.first_qa.resume.valid_row',lambda row:True)
class TestResume(TestCase):
    def test_start(self):
        self.assertEqual(starting_sample(['reject_answer']*6),6)
        self.assertEqual(starting_sample(['reject_reason']*7),7)
        self.assertIsNone(starting_sample(['accepted']))
        self.assertIsNone(starting_sample(['reject_ground']))
        self.assertEqual(starting_sample(['reject_answer']*3+['unresolved_answer']),6)

    def test_model(self):
        self.assertEqual(Terra.answer_model,M)
        self.assertEqual(M,'gpt-6.1-terra')

    def test_skip_archived(self):
        f=Fake({6,9,11})
        decisions,chosen=process(f,1,{},dict(q=7),{},sample,{'6'},False)
        self.assertEqual(chosen['q']['sample_idx'],9)
        self.assertEqual(sorted(decisions),[('q',7),('q',8),('q',9)])
        self.assertEqual(f.calls,[(7,'answer'),(8,'answer'),(9,'answer'),(9,'ground'),(9,'reason')])

    def test_full_range_if_repeated(self):
        f=Fake(set())
        decisions,chosen=process(f,1,{},dict(q=6),{},sample,set(),False)
        self.assertEqual(f.calls,[(i,'answer') for i in range(6,16)])
        self.assertFalse(chosen)

    def test_no_repeated_ground_call(self):
        f=Fake({6})
        result=visit(f,sample('q',6),True)
        self.assertEqual(result['result'],'accepted')
        self.assertEqual(f.calls,[(6,'answer'),(6,'reason')])

    def test_held_is_not_rejected(self):
        f=Fake(set())
        f.request=lambda role,row:None
        decisions,chosen=process(f,1,{},dict(q=6),{},sample,set(),False)
        self.assertEqual(len(decisions),1)
        self.assertEqual(decisions['q',6]['result'],'held_answer')
