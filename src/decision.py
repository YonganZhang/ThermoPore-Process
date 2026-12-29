"""Fail closed on missing runs or changed metrics. No model selection here."""
from lock import load,verify
from inventory import O,write,C3
from harness import evaluate,read,emit
import statistics as st,json
from pathlib import Path

def verdict():
    verify()
    cfg=json.loads(Path('configs/pilot.json').read_text())
    panel=load('pilot.json');rows=[];missing=[];speed=[];checks=errors=0
    for task in 'AB':
        path=O/('profile'+task)/'training.json'
        if not path.exists():missing.append(str(path));continue
        m=json.loads(path.read_text())
        speed.append(m['speed']);checks+=m['checks'];errors+=m['violations']
        cases=[(s,0) for s in cfg['seeds']] if task=='A' else [(7,f) for f in cfg['folds']]
        for seed,f in cases:
            expected=panel[task][2 if task=='A' else f]
            for kind in cfg['models']:
                folder=O/'runs'/task/f'{seed}-{f}'/kind
                if not (folder/'metrics.json').exists():
                    missing.append(str(folder));continue
                truth=read(folder/'truth.csv')
                assert set(r['sample_id'] for r in truth)==set(expected)
                assert len(truth)==len(expected)*(5 if task=='A' else 1)
                assert {int(r['seed']) for r in truth}=={seed}
                result=evaluate(read(folder/'pred.csv'),truth)
                saved=json.loads((folder/'metrics.json').read_text())
                assert saved['scores']==result
                if kind=='pore':
                    for name in ['training','checks']:
                        v=json.loads((folder/(name+'.json')).read_text())
                        if name=='training':speed.append(v['speed'])
                        errors+=v['violations'];checks+=v['checks']
                rows.append(dict(task=task,model=kind,seed=seed,fold=f,n=len(expected),primary=st.mean(z['value'] for z in result if task=='B' or float(z['task'].split('_')[-1])<=.1),full=st.mean(z['value'] for z in result),r2=saved.get('r2'),tail=saved.get('tail')))
    if rows:emit(O/'metrics.csv',rows)
    state='PENDING'
    if errors or (speed and min(speed)<15) or (O/'STOP.json').exists():state='STOP'
    if not missing and state=='PENDING':
        def a(k):return st.mean(r['primary'] for r in rows if r['task']=='A' and r['model']==k)
        refs=['spb_single','spb_multi']
        def win(f):
            b={r['model']:r for r in rows if r['task']=='B' and r['fold']==f}
            return all(b['pore'][m]<b[k][m] for k in refs for m in ['primary','tail'])
        state='PASS' if checks and all(a('pore')<a(k) for k in refs) and sum(map(win,range(5)))>=4 else 'STOP'
    res=dict(status=state,missing=missing,speed=speed,violations=errors,checks=checks,rows=rows)
    write(O/'gate.json',res)
    print(state,len(rows),'completed',len(missing),'missing',speed,errors,checks)
if __name__=='__main__':verdict()
