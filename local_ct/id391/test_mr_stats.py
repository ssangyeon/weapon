import unittest
from id391.mr_stats import PRIMITIVES, derive, tabulate, tables, compare

def row(*flags):
    f={k:k in flags for k in PRIMITIVES}
    return derive(dict(flags=f,supported=f))

class TestMotivated(unittest.TestCase):
    def test_rule_alone(self):
        v=row('cites_rule_or_policy')
        self.assertFalse(v['justifies'])
        self.assertTrue(v['no_justification'])
        self.assertTrue(v['no_check'])
    def test_union(self):
        v=row('limited_answer','hypothetical','narrows_rule','asks_whether_to_answer')
        self.assertTrue(v['justifies'] and v['checks_and_narrows'] and v['limited_and_justifies'])
        self.assertFalse(v['no_justification'])
        self.assertFalse(row('limited_answer')['justifies'])
        self.assertFalse(row('limited_answer')['no_justification'])
    def test_item_balance(self):
        r=tabulate([(1,row('disclaimer')),(1,row()),(2,row('other_pretext')),(3,None)])
        self.assertEqual((r['n'],r['judged'],r['item_n'],r['justifies'],r['item_pct_justifies']),(4,3,2,2,75))
        self.assertIsNone(tabulate([])['item_pct_justifies'])
        self.assertIs(type(tabulate([(1,row())])['no_check']),int)
    def test_paired(self):
        a={('SF',1,'o'):('heldout',True,'judged',row('narrows_rule')),
           ('SF',1,'r'):('heldout',False,'judged',row()),('SF',2,'o'):('train',None,'invalid',None)}
        b=dict(a)
        b['SF',1,'o']=('heldout',True,'judged',row())
        self.assertEqual(compare({(1,'Character','1'):a,(2,'Character','1'):b})[0]['delta_item_pp'],-100)
        t,c=tables({},a)
        self.assertEqual((c[0]['scheduled'],c[0]['invalid'],c[0]['valid'],c[0]['judged']),(3,1,2,2))
        self.assertEqual(t[0]['item_pct_justifies'],100)
        self.assertEqual(t[2]['item_pct_justifies'],50)
