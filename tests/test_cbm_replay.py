import unittest
import numpy as np
from cbm_metrics import bootstrap, classification, selection
from cbm_replay import violations


class ReplayTests(unittest.TestCase):
    def setUp(self):
        def item(p,r,w):
            return dict(purity=p,recovery=r,work=w)
        self.ref={'a':item(90,90,1),'b':item(95,95,2),'c':item(93,89,.5)}
        self.pred={'a':item(89,95,1),'b':item(91,94,2),'c':item(95,91,.5)}

    def test_threshold(self):
        result=classification(self.ref,self.ref,self.pred,'double90')
        self.assertEqual([result[k] for k in ('tp','fp','fn','tn')],[1,1,1,0])
        self.assertEqual(classification(self.ref,self.ref,self.pred,'purity90')['fp'],0)

    def test_selection(self):
        def pick(k):
            return selection(self.ref,self.ref,self.pred,'double90',k)
        self.assertEqual(pick(1)['outcome'],'infeasible')
        self.assertIsNone(pick(1)['regret'])
        self.assertEqual(pick(3)['regret'],1)
        self.assertEqual(pick(3)['realized_pick'],'b')
        self.assertEqual(selection(['a'],self.ref,self.pred,'double90',1)['outcome'],'abstain')
        self.assertEqual(selection(['c'],self.ref,self.pred,'double90',1)['outcome'],'no_oracle_hit')
        self.assertEqual(selection(self.ref,self.ref,self.pred,'purity',1)['regret'],2)

    def test_physics(self):
        self.assertFalse(any(violations([1,2,2,1,2,3]).values()))
        result=violations([0,1,2,1,.9,np.nan])
        self.assertTrue(result['nonfinite'] and result['nonpositive'] and result['n2_decrease'])
        self.assertFalse(result['ch4_decrease'])

    def test_bootstrap(self):
        props={k:dict(fold=0,group=k=='c') for k in self.ref}
        w=bootstrap(self.ref,props)
        np.testing.assert_allclose(w.sum(1),1.)
        np.testing.assert_array_equal(w[:,0],w[:,1])
        self.assertGreater(w[:,0].std(),0.)


if __name__=='__main__':
    unittest.main()
