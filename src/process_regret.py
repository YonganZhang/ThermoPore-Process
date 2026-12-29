"""Matched prediction replay on sealed-family-excluded hMOF test or CH4 OOF rows."""
import argparse, csv, json, math, os, zipfile
import numpy as np
from scipy.optimize import least_squares
from process_audit import cost
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from process_bed import A,Q,O,S,PANEL,run,read,save,sha

COAL=['CO2_q_0.01','CO2_q_0.05','CO2_q_0.1','CO2_q_0.5','CO2_q_2.5','N2_q_0.09','N2_q_0.9']
CBM=[f'{g}_loading_{p}' for g in ['CH4','N2'] for p in ['0.1','1','10']]
# Same positive two-site projection as upstream q3panel.project (c7392224).
def project(p,q,mix=False,*,diagnostics=None):
    # positive common site capacities, two affinities per species. Mixture data
    # constrain a single composition path; the off-path extension is a scenario.
    def predict(x):
        par=np.exp(x).reshape(3,2)
        if mix:
            z=par[1:,:,None]*np.array(p[0])*.5
            return (par[0,:,None]*z/(1+z.sum(0))).sum(1)
        return [np.sum(par[0,:,None]*b[:,None]*v/(1+b[:,None]*v),axis=0) for b,v in zip(par[1:],p)]
    def residual(x):
        errors=np.concatenate([(a-b)/np.maximum(.02,b) for a,b in zip(predict(x),q)])
        return np.r_[errors,.002*(x[4]-x[5])]
    fits=[]
    for b1,b2 in [(100,.8),(2,.05),(30,3)]:
        x0=np.log([max(.05,max(q[0])*.35),max(.1,max(q[0])),b1,b2,.1,.03])
        fits.append(least_squares(residual,x0,bounds=(np.log([.0001]*2+[1e-8]*4),np.log([150]*2+[1e5]*4)),max_nfev=220))
    r=min(fits,key=lambda f:f.cost)
    if diagnostics is not None:
        diagnostics.update(converged=bool(r.success),status=int(r.status),nfev=int(r.nfev))
    qs=predict(r.x)
    return np.exp(r.x).reshape(3,2).tolist(),[float(np.mean(abs(a-b))) for a,b in zip(qs,q)],float(np.sqrt(np.mean(r.fun[:-1]**2)))

def load_predictions(paths,keys,expected,seed):
    got={};kind=set()
    for path in paths:
        with path.open() as file:
            for r in csv.DictReader(file):
                c,k=r['sample_id'],r['task']
                if c not in expected or k not in keys or int(r['seed'])!=seed: continue
                if str(expected[c])!=r['fold']: raise ValueError(('wrong fold',c))
                x=float(r['prediction'])
                if (c,k) in got or not math.isfinite(x) or x<=0: raise ValueError(('invalid or duplicate',c,k))
                got[c,k]=x;kind.add(r['kind'])
    if len(kind)!=1 or len(got)!=len(expected)*len(keys): raise ValueError(('incomplete predictions',kind,len(got),len(expected)))
    return {c:[got[c,k] for k in keys] for c in expected},kind.pop()

def inputs(task,subset=None):
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    assert sha(A/'splits.csv')=='3b7152b3fdf3699bd926a161ff6d9cb312c8cd56cc4b03018cd2d0ac128c79f2'
    assert sha(S/'panel.json')=='54092110e5e9b41ff9246c511db02bd0289a04b3a7b1287ea43c7add2458bb60'
    allowed={r['id'] for r in read(A/'splits.csv') if r['role']=='dev'}
    assert sha(Q/'cohort.json')=='7beef3c089fd81c37a1be2fed620b29de53a2db3446a2f1853a1230ab2828086'
    assert sha(Q/'folds.json')=='57b474a4c67eae149fa51220c5b80dab709c5c3b7ec8dde67b4c34d763131612'
    if task=='cbm':
        folds=json.loads((Q/'folds.json').read_bytes())['ch4n2']
        expected={c:i for i,ids in enumerate(folds) for c in ids if c in PANEL}
    else:
        expected={c:0 for c in json.loads((Q/'cohort.json').read_bytes())['test']}
    if subset:
        assert len(set(subset))==len(subset) and set(subset)<=expected.keys()
        expected={c:expected[c] for c in subset}
    assert expected.keys()<=allowed
    return expected

def properties(task,expected):
    if task=='cbm':
        return {c:(sum(PANEL[c]['q'],[]),[18.,12.],PANEL[c]['rho']) for c in expected}
    from families import atoms
    import hashlib
    assert sha(A/'clean_hmof.json')=='85abea95e8af92b03d04adcd608d3bc6d4780d037fa98673610ebee33f9611b3'
    labels=json.loads((A/'clean_hmof.json').read_bytes())
    hashes={r['id']:r['sha256'] for r in read(A/'splits.csv') if r['id'] in expected and r['role']=='dev'}
    out={}
    with zipfile.ZipFile(Path(os.environ['D'])/'mofdb.zip') as archive:
        for c in expected:
            raw=archive.read(c+'.cif')
            assert hashlib.sha256(raw).hexdigest() in hashes[c].split('|')
            a=atoms(raw);rho=float(a.get_masses().sum()/a.get_volume()*1660.53906660)
            row=labels[c]
            # Isolate uptake error. Shared heats are auxiliary scenario inputs, never model outputs.
            heat=[row[k] if row.get(k,0)>0 else v for k,v in [('CO2_heat_0.1',22.54875),('N2_heat_0.9',12.2014)]]
            out[c]=([row[k] for k in COAL],heat,rho)
    return out

def spec(c,task,q,heat,rho,cells):
    mix=task=='cbm'
    pressure=[np.array([.1,1.,10.])]*2 if mix else [np.array([.01,.05,.1,.5,2.5]),np.array([.09,.9])]
    split=len(pressure[0])
    sites,_,rel=project(pressure,[np.array(q[:split]),np.array(q[split:])],mix)
    scenario=[125,35,120,190000,10000,cells,None,1] if mix else [160,40,115,8000,1900,cells,None,3.42]
    return ['matched',c,*scenario,dict(sites=sites,heat=heat,rho=rho,fit_rmse=rel)]

def score(rows,task):
    if any(not r['valid'] for r in rows): raise ValueError('failed CSS or balances, ranking blocked')
    target=90 if task=='cbm' else 95
    values={}
    for r in rows:
        data=dict(purity=r['purity'],recovery=r['recovery'],work=r['work'])
        if task=='coal':
            for price in (10,30,50):
                tea=cost(r['work'],r['productivity'],r['rho'],r['recovery'],price)
                if not tea['in_range']: raise ValueError('TEA out of range')
                data['usd_t_'+str(price)]=tea['usd_t']
        values[r['id']]=dict(metrics=data,feasible=bool(r['purity']>=target and r['recovery']>=90))
    return values

def regret(ref,pred):
    if not ref or ref.keys()!=pred.keys(): raise ValueError('unpaired')
    valid={c for c,v in ref.items() if v['feasible']}
    selected={c for c,v in pred.items() if v['feasible']}
    out=dict(n=len(ref),reference_hits=len(valid),predicted_hits=len(selected),
             false_positives=sorted(selected-valid),misses=sorted(valid-selected),metrics={})
    for k in next(iter(ref.values()))['metrics']:
        delta=[pred[c]['metrics'][k]-ref[c]['metrics'][k] for c in ref]
        r=dict(mae=float(np.mean(np.abs(delta))),bias=float(np.mean(delta)))
        if k not in ['purity','recovery']:
            def best(ids,source): return min(ids,key=lambda c:(source[c]['metrics'][k],c),default=None)
            oracle=best(valid,ref);pick=best(selected,pred)
            r.update(oracle=oracle,pick=pick,regret=ref[pick]['metrics'][k]-ref[oracle]['metrics'][k] if pick in valid else None)
        out['metrics'][k]=r
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('task',choices=['cbm','coal'])
    ap.add_argument('--pore',type=Path,nargs='+')
    ap.add_argument('--phys',action='store_true',help='Use pinned seed-1 hMOF holdout export')
    ap.add_argument('--spb',type=Path,nargs='+',required=True)
    ap.add_argument('--ids',nargs='+')
    ap.add_argument('--seed',type=int,default=1)
    ap.add_argument('--workers',type=int,choices=range(1,11),default=1)
    args=ap.parse_args()
    if not (args.pore or args.phys): ap.error('specify --pore or --phys')
    if args.phys and (args.task!='coal' or args.seed!=1): ap.error('--phys requires coal and seed 1')
    expected=inputs(args.task,args.ids)
    keys=CBM if args.task=='cbm' else COAL
    predictions={};sources={}
    if args.phys:
        from cbm_phys import heldout
        values,paths=heldout()
        predictions['phys']={c:values[c] for c in expected}
        if any(not math.isfinite(v) or v<=0 for q in predictions['phys'].values() for v in q):
            raise ValueError('invalid Phys holdout prediction')
        sources['phys']=dict(kind='phys',hashes=[sha(p) for p in paths])
    for model,paths in [('pore',args.pore),('spb',args.spb)]:
        if not paths: continue
        predictions[model],kind=load_predictions(paths,keys,expected,args.seed)
        sources[model]=dict(kind=kind,hashes=[sha(p) for p in paths])
    if any(k not in v['kind'].lower() for k,v in sources.items()):
        raise ValueError('expected PoreCavNet and SpbNet model identifiers')
    data=properties(args.task,expected)
    predictions['reference']={c:v[0] for c,v in data.items()}
    result={}
    for model,values in predictions.items():
        specs=[spec(c,args.task,values[c],heat,rho,40) for c,(_,heat,rho) in data.items()]
        with ProcessPoolExecutor(args.workers) as pool:
            result[model]=score(list(pool.map(run,specs)),args.task)
    report=dict(inputs=sources,task=args.task,seed=args.seed,results=result,
                errors={k:regret(result['reference'],result[k]) for k in sources})
    save(O/f'regret_{args.task}_{args.seed}.json',report)
if __name__=='__main__': main()
