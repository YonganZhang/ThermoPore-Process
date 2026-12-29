"""Matched 4B hMOF replay. The compared models vary only the seven loadings."""
import argparse
import csv
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from process_bed import A, O, Q, S, deck, read, save, sha, simulate, put
from process_regret import COAL, inputs, properties, project, load_predictions

ROOT=O/'downstream_coal'
EXPORT=Q.parent/'stage3_q3_arch/export_for_process_4b'
LOCK='90a76b8e98868007df1c63be49a5fdae78f3dff209c3b686409cac031a6a112b'
MODELS=('oracle','phys_4996','spb_multi')
SCENARIO=[160,40,115,8000,1900,40,None,3.42]
TEMPLATE=S/'coal/CALF-20.input.json'
PRESSURES=[np.array([.01,.05,.1,.5,2.5]),np.array([.09,.9])]
FALLBACK=12.2014

def table(name,rows,root=ROOT):
    rows=list(rows)
    tmp=root/(name+'.part')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(root/(name+'.csv'))

def quality(q):
    assert len(q)==7 and all(map(math.isfinite,q))
    return dict(nonpositive=sum(x<=0 for x in q),co2_decrease=sum(a>b for a,b in zip(q[:4],q[1:5])),
                n2_decrease=int(q[5]>q[6]))

def verify_export():
    assert sha(EXPORT/'SHA256SUMS')==LOCK
    for line in (EXPORT/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split()
        assert sha(EXPORT/name)==digest
    assert sha(Path(__file__).with_name('process_regret.py'))==json.loads((EXPORT/'metadata.json').read_bytes())['process_regret_sha256']
    spec=json.loads((EXPORT/'split.json').read_bytes())
    expected=inputs('coal')
    split=spec['split']
    groups={}; hashes={}
    union=set().union(*split.values())
    meta={r['id']:r for r in read(A/'splits.csv') if r['id'] in union and r['role']=='dev'}
    assert union==meta.keys() and len(union)==5396
    assert set(split['test'])==expected.keys() and spec['columns'][:7]==COAL
    cohort=json.loads((Q/'cohort.json').read_bytes())
    for k,n,ng in [('independent',4996,3),('val',200,1),('test',200,12)]:
        ids=split[k]
        assert len(set(ids))==len(ids)==n and set(ids)<=set(cohort[k])
        assert len({meta[c]['group'] for c in ids})==ng
        for c in ids:
            assert groups.setdefault(meta[c]['group'],k)==k
            for h in meta[c]['sha256'].split('|'):
                assert hashes.setdefault(h,k)==k
    assert len(hashes)==5396
    rows={}
    for r in read(EXPORT/'aligned.csv'):
        c,k=r['sample_id'],r['task']
        assert c in expected and meta[c]['group']==r['family'] and (c,k) not in rows
        rows[c,k]=r
    assert len(rows)==2800
    models={}
    for m in MODELS[1:]:
        predictions,kind=load_predictions([EXPORT/m/'pred.csv'],COAL,expected,1)
        assert kind in (m,'porecavnet_'+m)
        raw=read(EXPORT/m/'raw_pred.csv')
        assert len(raw)==len({(r['sample_id'],r['task']) for r in raw})==2800
        for r in raw:
            assert r['kind']==kind and r['fold']=='0' and r['seed']=='1'
            assert float(r['prediction'])==float(rows[r['sample_id'],r['task']][m])
        models[m]={}
        for c,q in predictions.items():
            orig=[float(rows[c,k][m]) for k in COAL]
            assert q==[x if x>0 else 1e-8 for x in orig]
            models[m][c]=dict(q=q,raw=orig)
    return expected,meta,rows,models

def freeze():
    expected,meta,rows,models=verify_export()
    print('matched split verified, reading crystal properties',flush=True)
    props=properties('coal',expected)
    ids={}
    for c,(q,heat,rho) in props.items():
        assert all(float(np.float32(v))==float(rows[c,k]['truth']) for k,v in zip(COAL,q))
        fallback=not rows[c,'N2_heat_0.9']['truth']
        for h,k in zip(heat,('CO2_heat_0.1','N2_heat_0.9')):
            if rows[c,k]['truth']: assert float(np.float32(h))==float(rows[c,k]['truth'])
            else: assert h==FALLBACK
        ids[c]=dict(family=meta[c]['group'],rho=rho,heat=heat,fallback=fallback,
                    cif=meta[c]['sha256'],oracle=dict(raw=q,q=q),**{m:models[m][c] for m in models})
    panel=dict(export=LOCK,template=sha(TEMPLATE),scenario=SCENARIO,ids=ids)
    dest=ROOT/'panel.json'
    if dest.exists(): assert panel==json.loads(dest.read_bytes())
    else: save(dest,panel)
    return ids

def make_deck(c,prop,sites):
    # Force the same base template even for the one ID in the previous panel.
    obj=deck('CALF-20',*SCENARIO,prediction=dict(sites=sites,heat=prop['heat']))
    d=obj['value0']
    ad=d['Adsorbent_Directory']['Adsorbents'][0]['value']
    ad['Name']=d['Bed']['Layers']['Layers'][0]['Name']=c
    put(ad['Density'],prop['rho']*.65)
    return obj

def solve(c,m,prop,root=ROOT):
    start=time.monotonic()
    folder=root/'runs'/m
    path=folder/(c+'.deck')
    dest=folder/(c+'.json')
    values=prop[m]
    q=values['q']
    r=dict(id=c,model=m,**values,**quality(values['raw']),valid=False,status='fit_failure')
    if dest.exists():
        old=json.loads(dest.read_bytes())
        assert all(old[k]==v for k,v in values.items())
        if 'sha' in old and sha(path)==old['sha']:
            assert json.loads(path.read_bytes())==make_deck(c,prop,old['sites'])
            return old
    try:
        assert min(q)>0
        diag={}
        sites,mae,rel=project(PRESSURES,[np.array(q[:5]),np.array(q[5:])],diagnostics=diag)
        assert np.isfinite(sites).all() and np.min(sites)>0 and math.isfinite(rel)
        r.update(fit=diag,sites=sites,fit_mae=mae,fit_rmse=rel,status='solver_failure')
        path.write_text(json.dumps(make_deck(c,prop,sites),allow_nan=False))
        result=simulate(path)
        assert result['dt']==365 and result['gas']!='Methane'
        json.dumps(result,allow_nan=False)
        r.update(result,status='valid' if result['valid'] else 'quality_failure')
    except Exception as e:
        r['error']=repr(e)
    r['seconds']=time.monotonic()-start
    save(dest,r)
    return r

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',choices=range(1,11),type=int,default=10)
    args=p.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    ROOT.mkdir(exist_ok=True)
    ids=freeze()
    for m in MODELS: (ROOT/'runs'/m).mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs=[pool.submit(solve,c,m,ids[c]) for c in sorted(ids) for m in MODELS]
        for i,f in enumerate(as_completed(jobs),1):
            r=f.result()
            print(i,len(jobs),r['id'],r['model'],r['status'],r.get('error',''),round(r['seconds'],2),flush=True)

if __name__=='__main__': main()
