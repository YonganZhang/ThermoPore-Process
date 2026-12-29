"""Independent joined residual audit triggered by completed CoRE Seed 1 comparisons."""
from check_q3 import Q,cohort_check,score,load,write,sha,C3
from collections import defaultdict
import csv,math,statistics as st
def records(task,kind):
    rows={}
    for i in range(5):
        p=Q/'runs'/task/str(i)/kind/'pred.csv'
        with p.open() as f:
            for r in csv.DictReader(f):
                k=r['task'],r['sample_id']
                assert k not in rows and r['seed']=='1' and int(r['fold'])==i
                rows[k]=(i,float(r['truth']),float(r['prediction']))
    return rows
def verify(other,folds):
    summary=load(Q/f'gate_{other}.json')
    assert len(summary['metrics'])==12
    runs=Q/'runs'
    losses=[];tails=[];counts={}
    for task,sets in folds.items():
        counts[task]=n=score(task,sets,'pore')
        assert n==score(task,sets,other)
        left=records(task,'pore');right=records(task,other)
        assert left.keys()==right.keys()
        for i in range(5):
            path=runs/task/str(i)/'pore'
            meta=load(path/'train.json')
            assert meta['seed']==1 and meta['params']==7592652 and meta['sha256']==sha((path/'best.pt').read_bytes())
            phys=load(path/'physics_2.json')
            assert phys['bad']==0 and phys['n']==2*len(sets[i])
        keys=defaultdict(list)
        for (k,c),(f,y,p) in left.items():
            j,t,b=right[k,c];assert j==f and y==t
            keys[k].append(dict(task=task,target=k,id=c,fold=f,truth=y,pore=p,baseline=b,abs_error=abs(y-p),baseline_abs=abs(y-b),excess_sse=(y-p)**2-(y-b)**2))
        for key,r in sorted(keys.items()):
            tails+=sorted(r,key=lambda t:-t['abs_error'])[:5]
            for f in range(5):
                sub=[a for a in r if a['fold']==f]
                losses.append(dict(task=task,target=key,fold=f,n=len(sub),pore_mae=st.mean(a['abs_error'] for a in sub),baseline_mae=st.mean(a['baseline_abs'] for a in sub),bias=st.mean(a['pore']-a['truth'] for a in sub),excess_sse=sum(a['excess_sse'] for a in sub)))
        for r in summary['metrics']:
            if r['task']!=task:continue
            g=r['gas'];k=r['metric']
            for a,b in [('pore','pore'),('baseline',other)]:
                val=load(runs/task/(b+'.json'))
                v=st.mean(z[k] for key,z in val.items() if key.startswith(g+'_'))
                assert math.isclose(r[a],v,rel_tol=1.e-8)
            assert r['won']==(r['pore']>r['baseline'] if k=='r2' else r['pore']<r['baseline'])
    for key,rows in [('folds',losses),('tails',tails)]:
        with (Q/f'{key}_vs_{other}.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    failed=[r['gas']+'_'+r['metric'] for r in summary['metrics'] if not r['won']]
    assert ('STOP' if failed else 'CONTINUE')==summary['status']
    result=dict(counts=counts,failed=failed,physics_bad=0,status=summary['status'],comparator=other)
    write(Q/f'checked_{other}.json',result);print(result)
if __name__=='__main__':
    splits=cohort_check()
    assert (Q/'gate_lightgbm.json').exists()
    for method in ['lightgbm','spb_multi','spb_single']:
        if (Q/f'gate_{method}.json').exists():verify(method,splits)
