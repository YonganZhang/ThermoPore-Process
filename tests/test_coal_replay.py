import unittest
from coal_metrics import classify, confusion, selection, paired, decorate
from coal_replay import quality


class CoalTests(unittest.TestCase):
    def setUp(self):
        def row(p,r,w):
            return dict(valid=True,purity=p,recovery=r,work=w)
        self.ref={'a':row(95,90,100),'b':row(96,94,110),'c':row(94,99,90)}
        self.pred={'a':row(99,89,102),'b':row(96,90,105),'c':row(95,90,95)}

    def test_clamp(self):
        self.assertFalse(any(quality([1,2,3,4,5,.1,.1]).values()))
        bad=quality([0,2,1,3,4,1,-1])
        self.assertEqual(list(bad.values()),[2,1,1])

    def test_threshold(self):
        self.assertTrue(classify(self.ref['a']))
        out=confusion(self.ref,self.ref,self.pred,'both')
        self.assertEqual([out[k] for k in ('tp','fp','fn','tn')],[1,1,1,0])
        self.assertEqual(confusion(self.ref,self.ref,self.pred,'purity')['fn'],0)

    def test_shortlist(self):
        def pick(k):
            return selection(self.ref,self.ref,self.pred,'work',k)
        self.assertIsNone(pick(1)['regret'])
        self.assertEqual(pick(1)['status'],'infeasible')
        self.assertEqual(pick(3)['regret'],10)
        self.assertEqual(pick(3)['regret_pct'],10)
        self.pred['b']['valid']=False
        self.assertIsNone(pick(3)['regret'])
        self.assertEqual(selection(['a'],self.ref,self.pred,'work',1)['status'],'abstain')
        self.assertEqual(selection(['c'],self.ref,self.pred,'work',1)['status'],'no_oracle_hit')

    def test_paired(self):
        props={c:dict(family='A' if c!='b' else 'B') for c in self.ref}
        data=dict(oracle=self.ref,phys_4996=self.ref,spb_multi=self.pred)
        result=paired(list(props),props,data,'work')
        self.assertEqual(result['delta'],-4)
        self.assertLess(result['ci_high'],0)
        self.assertEqual(result['families'],2)

    def test_tea(self):
        r=dict(self.ref['a'],rho=300,productivity=1.3,raw=[1]*7)
        decorate(r)
        self.assertTrue(r['tea_valid'] and r['pass_95_90'])
        self.assertAlmostEqual(r['usd_t_10']+r['usd_t_50'],2*r['usd_t_30'])


if __name__=='__main__': unittest.main()
