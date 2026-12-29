import sys,unittest,tempfile,subprocess,json,os
from pathlib import Path
from harness import evaluate,emit,read
def row(i,v):return dict(task='t',seed=7,sample_id=i,truth=v,prediction=v)
class Contract(unittest.TestCase):
    def test_join(self):
        r=[row('a',0),row('b',3)]
        self.assertEqual(evaluate(r,r[::-1])[0]['value'],0)
        for bad in ([],r[:1],r+r,[dict(r[0],seed=8),r[1]],[dict(r[0],task='x'),r[1]],[row('a',float('nan')),r[1]]):
            with self.assertRaises(ValueError):evaluate(bad,r)
    def test_swaps(self):
        with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as d:
            path=Path(d); inp=path/'input.csv'
            def call(*args,fail=False):
                p=subprocess.run([sys.executable,'-B','src/harness.py',*args,'--run',d],capture_output=True,text=True)
                self.assertEqual(p.returncode==0,not fail,p.stderr)
                return p.stdout
            call('eval',fail=True);call('replay',fail=True)
            emit(inp,[row('a',0),row('b',0),row('c',9)])
            emit(path/'truth.csv',read(inp)[::-1])
            for model,value in [('mean',3),('median',0)]:
                call('fit','--model',model,'--input',inp);call('predict','--input',inp)
                self.assertEqual(float(read(path/'pred.csv')[0]['prediction']),value)
                self.assertNotEqual(json.loads(call('eval'))[0]['value'],json.loads(call('eval','--metric','rmse'))[0]['value'])
            self.assertEqual(json.loads(call('replay','--input',inp))[0]['value'],0)
if __name__=='__main__':unittest.main()
