import unittest
from process_bed import PANEL, Q, deck, ptr, val
from process_regret import spec, inputs, load_predictions, CBM, regret
from process_report import paired
from process_audit import cost

class ProcessTests(unittest.TestCase):
    def test_cost(self):
        a,b,c=[cost(120,1.5,300,92,price) for price in (10,30,50)]
        self.assertAlmostEqual(a['usd_t']+c['usd_t'],2*b['usd_t'])
        self.assertAlmostEqual(a['power'],9.6)
        self.assertAlmostEqual(a['inventory']*5,c['inventory'])

    def test_time(self):
        d=deck('hMOF-5032952',180,40,130,13500,1650,80,None,5)['value0']
        steps=d['Cycle']['Step_List']
        self.assertEqual([val(x,'Step_Time') for x in steps],[50,130,40,130,50])
        p=ptr(ptr(steps[3]['Bottom_Boundary_Condition'])['Boundary_Pressure'])
        self.assertEqual(val(p,'End_Value'),1650)
        self.assertEqual(val(p,'Step_Time'),130)
        self.assertRaises(AssertionError,deck,'13X',20,30,150,6000,1800,40)
        self.assertRaises(AssertionError,deck,'not_allowed',120,30,150,6000,1800,40)

    def test_replay(self):
        for c in ['DIWNAA_clean','hMOF-5014057']:
            r=PANEL[c]
            s=spec(c,r['task'],sum(r['q'],[]),r['heat'],r['rho'],16)
            # SciPy/BLAS changes the last digits of nonlinear fits. Check the
            # refit numerically, then replay the exact archived coefficients.
            import numpy as np
            np.testing.assert_allclose(s[-1]['sites'], r['sites'], rtol=5e-5, atol=1e-10)
            self.assertAlmostEqual(s[-1]['fit_rmse'], r['relative_rmse'], delta=1e-7)
            frozen = dict(s[-1], sites=r['sites'])
            self.assertEqual(deck(*s[1:-1], frozen), deck(*s[1:-1]))

    def test_matching(self):
        self.assertEqual(inputs('coal',['hMOF-5014057']),{'hMOF-5014057':0})
        expected=inputs('cbm')
        self.assertEqual(len(expected),15)
        self.assertNotIn('XILLEL_clean',expected)
        paths=sorted((Q/'runs/ch4n2').glob('*/lightgbm/pred.csv'))
        c='DIWNAA_clean'
        self.assertEqual(len(paths),5)
        predictions,kind=load_predictions(paths,CBM,{c:expected[c]},1)
        self.assertEqual(kind,'lightgbm')
        self.assertEqual(len(predictions[c]),6)
        self.assertRaises(ValueError,load_predictions,paths*2,CBM,{c:expected[c]},1)
        self.assertRaises(ValueError,load_predictions,paths,CBM,{c:expected[c]},2)

    def test_infeasible_pick(self):
        def row(w,feasible=True): return dict(metrics=dict(work=w),feasible=feasible)
        r={'a':row(1),'b':row(2),'c':row(3,False)}
        p={'a':row(2),'b':row(1),'c':row(.5)}
        self.assertIsNone(regret(r,p)['metrics']['work']['regret'])
        p['c']['feasible']=False
        self.assertEqual(regret(r,p)['metrics']['work']['regret'],1)

    def test_mesh(self):
        x=dict(id='test',ads=150,blow=40,evac=90,pi_bar=2.4,pl_bar=.1,flow=1,
               cells=40,purity=90.1,recovery=92,work=.325,productivity=4,valid=True,hit=True,source='x')
        y=dict(x,cells=80,purity=89.99,hit=False)
        self.assertFalse(list(paired([x,y]))[0]['both_hit'])
        self.assertFalse(list(paired([x,dict(y,purity=91,hit=True)]))[0]['mesh_ok'])

if __name__=='__main__': unittest.main()
