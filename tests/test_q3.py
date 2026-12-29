import unittest, numpy as np, math, json, pickle, os
from q3metrics import metrics,group_folds,C3,CH,columns,targets
from q3data import Q,permitted,cohort,sha
from q3process import equilibrium,iast,tea,power_ncac
from q3bed import work
import pytest
class Tests(unittest.TestCase):
    @pytest.fixture(autouse=True)
    def set_graphs(self, graphs_cpu):
        self.graphs_cpu=graphs_cpu
    def test_energy(self):
        p=[1e4,1e4];n=[1.,1.];T=[298,298];t=[0,1]
        self.assertAlmostEqual(work(p,n,T,t),8.314462618*298*3.5/.72*(10**(2/7)-1))
        self.assertEqual(work(p,n,T,t,True),0)
        with self.assertRaises(ValueError):work([0,1],n,T,t)
    def test_cost(self):
        r=tea(installed_usd=1000,annual_fixed_usd=20,annual_other_usd=30,discount=0,years=10,captured_t_y=10,kwh_t=100,usd_kwh=.06)
        self.assertEqual(r['total_usd_captured_t'],21)
        self.assertAlmostEqual(power_ncac(70,45,.1,.6),50)
        with self.assertRaises(ValueError):power_ncac(70,45,.7,.6)
    def test_iast(self):
        a=np.array([[4.],[4.]])
        b=np.array([[3.],[.2]])
        y=np.array([.15,.85])
        for p in [1e-7,.01,.5,1,10,100]:
            z=b.ravel()*y*p
            np.testing.assert_allclose(iast(a,b,y,p),4*z/(1+sum(z)),rtol=1e-8)
        np.testing.assert_allclose(iast(a,b,[1,0],1),[3,0])
        np.testing.assert_array_equal(iast(a,b,y,0),[0,0])
        with self.assertRaises(ValueError):iast(a,b,[.2,.81],2)
        a=np.array([[2.,4.],[2.,4.]])
        b=np.array([[.2,3.],[.2,3.]])
        np.testing.assert_allclose(iast(a,b,y,1),y*(2/6+3),rtol=1e-8)
        _,cold=equilibrium(a,b,np.full_like(a,20),290,298)
        self.assertTrue((cold>b).all())
    def test_tail(self):
        y=np.arange(20);z=y*2
        r=metrics(y,z)
        self.assertEqual(r['top5_sse'],sum(i*i for i in range(15,20)))
        self.assertEqual(r['p95_rmse'],19)
        with self.assertRaises(ValueError):metrics([1,2],[1,np.nan])
    def test_split(self):
        from q3data import cohort_from_ids
        meta,p=cohort_from_ids(json.loads((Q/'hmof_ids_clean.json').read_bytes()),
                               {t:json.loads((Q/(t+'_ids.json')).read_bytes()) for t in (CH,C3)})
        self.assertEqual(p,json.loads((Q/'cohort.json').read_bytes()))
        groups=[{meta[c]['group'] for c in p[k]} for k in ['independent','val','test']]
        self.assertEqual(sum(map(len,groups)),len(set.union(*groups)))
        folds=group_folds(meta,p)
        self.assertEqual(folds,json.loads((Q/'folds.json').read_bytes()))
        self.assertEqual([len(x) for x in folds[CH]],[608]*4+[607])
        print('Cohorts', {k:len(v) for k,v in p.items()})
    def test_transfer(self):
        import torch
        from q3train import Multi,physics,pack
        from harness import restore
        from harness import save
        torch.manual_seed(73)
        x=pack(self.graphs_cpu)
        save(Q/'smoke', {'state':Multi('full').state_dict()})
        ck=restore(Q/'smoke')
        torch.set_num_threads(1)
        for task,cols in [('full',28),(C3,3),(CH,6)]:
            net=Multi(task)
            net.transfer(ck)
            self.assertEqual(sum(v.numel() for v in net.parameters()),7592652)
            y=net(x)
            self.assertEqual(tuple(y.shape),(3,cols))
            self.assertFalse(physics(net(x,True)).any())
            if task==C3:torch.testing.assert_close(y[:,0],y[:,1]-y[:,2])
            y.sum().backward();self.assertTrue(torch.isfinite(net.head[-1].weight.grad).all())
    def test_bed(self):
        from q3bed import CASES,B
        for case in CASES:
            d=json.loads((B/(case+'.json')).read_bytes());r=d['result']
            self.assertTrue(r['physics'])
            self.assertAlmostEqual(sum(v['J'] for v in d['streams'].values())/(d['evac_mol']*.04401*3600),r['work_kWh_t'])
            self.assertEqual(r['design_95_90'],r['purity_pct']>=95 and r['recovery_pct']>=90)
        self.assertFalse(json.loads((B/'gate.json').read_bytes())['screening'])
if __name__=='__main__':unittest.main(verbosity=2)
