"""Q3.5 4A. Freeze the panel before using predictions, then solve all sources."""
import argparse
import csv
import hashlib
import json
import math
import os
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from process_bed import A, O, Q, S, PANEL, deck, put, read, save, sha, simulate
from process_regret import CBM, project

ROOT = O / 'downstream_cbm'
ARCH = Q.parent / 'stage3_q3_arch' / 'export_for_process'
MODELS = ('oracle','pore','spb_multi','lightgbm','phys')
FIXED = [125,35,120,190000,10000,40,None,1]
BASE = 'DIWNAA_clean'
TEMPLATE = S/'cbm'/(BASE+'.input.json')
LOCKS = {
    A/'splits.csv': '3b7152b3fdf3699bd926a161ff6d9cb312c8cd56cc4b03018cd2d0ac128c79f2',
    A/'ch4n2.csv': '736ec1061083ecfc4c9ce1d9c106eb409f41d495f766ac3becba36d50e7096c8',
    A/'tsd.csv': '633bdf502f62ab77b2c3dfae527812651253e2b5e239d4cded01547f933228e2',
    Q/'folds.json': '57b474a4c67eae149fa51220c5b80dab709c5c3b7ec8dde67b4c34d763131612',
    Q/'cohort.json': '7beef3c089fd81c37a1be2fed620b29de53a2db3446a2f1853a1230ab2828086',
    S/'panel.json': '54092110e5e9b41ff9246c511db02bd0289a04b3a7b1287ea43c7add2458bb60',
}

def table(name,rows):
    rows=list(rows)
    tmp=ROOT/(name+'.part')
    with tmp.open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(ROOT/(name+'.csv'))

def violations(q):
    x=np.array(q,dtype=float).reshape(2,3)
    return {'nonfinite':bool(not np.isfinite(x).all()),
            'nonpositive':bool(np.any(x<=0)),
            'ch4_decrease':bool(np.any(np.diff(x[0])<0)),
            'n2_decrease':bool(np.any(np.diff(x[1])<0))}

def freeze():
    from families import atoms
    assert all(sha(p)==v for p,v in LOCKS.items())
    folds=json.loads((Q/'folds.json').read_bytes())['ch4n2']
    ids={c:i for i,f in enumerate(folds) for c in f}
    assert len(ids)==sum(map(len,folds))==3039 and len(folds)==5
    assert sorted(ids)==sorted(json.loads((Q/'cohort.json').read_bytes())['ch4n2'])
    meta={r['id']:r for r in read(A/'splits.csv') if r['id'] in ids and r['role']=='dev'}
    assert meta.keys()==ids.keys()
    groups={}
    for c,r in meta.items():
        for key in [r['group'],*r['sha256'].split('|')]:
            assert groups.setdefault(key,ids[c])==ids[c]
    tsd={r['id']:float(r['0']) for r in read(A/'tsd.csv') if r['id'] in ids}
    truth={r['id']:[float(r[str(i)]) for i in range(6)] for r in read(A/'ch4n2.csv') if r['id'] in ids}
    assert truth.keys()==ids.keys()
    ok={c for c,q in truth.items() if tsd.get(c,0)>=300 and not any(violations(q).values())}
    original=ids.keys() & PANEL.keys()
    assert len(original)==15 and original<=ok
    def aps(c):
        q=truth[c]
        return (q[2]-q[1])*q[2]/q[5]
    chosen=set(original)
    used={meta[c]['group'] for c in chosen}
    for f in range(5):
        count=sum(ids[c]==f for c in chosen)
        for c in sorted(ok-chosen,key=lambda c:(-aps(c),c)):
            if count==8: break
            group=meta[c]['group']
            if ids[c]==f and group not in used:
                chosen.add(c)
                used.add(group)
                count+=1
        assert count==8
    rows={}
    with zipfile.ZipFile(A/'core.zip') as archive:
        for c in sorted(chosen):
            raw=archive.read(c+'.cif')
            digest=hashlib.sha256(raw).hexdigest()
            assert digest in meta[c]['sha256'].split('|')
            structure=atoms(raw)
            density=float(structure.get_masses().sum()/structure.get_volume()*1660.53906660)
            if c in original:
                assert math.isclose(density,PANEL[c]['rho']) and truth[c]==sum(PANEL[c]['q'],[])
            rows[c]=dict(id=c,fold=ids[c],group=meta[c]['group'],original=c in original,
                         tsd=tsd[c],rho=density,aps=aps(c),cif_sha256=digest)
    panel=dict(ids=rows,eligible=len(ok),n_groups=len(used),n_complete=sum(np.isfinite(q).all().item() for q in truth.values()),
               folds=ids,truth={c:[v if math.isfinite(v) else None for v in q] for c,q in truth.items()},
               sha256={str(p):v for p,v in LOCKS.items()},template=sha(TEMPLATE))
    out=ROOT/'frozen.json'
    if out.exists(): assert json.loads(out.read_bytes())==panel
    else: save(out,panel)
    table('panel',rows.values())
    print('panel',len(rows),'families',len(used),'eligible',len(ok),'original',len(original))
    return panel

def predictions(model,panel):
    truth=panel['truth']
    if model=='oracle': return truth,[A/'ch4n2.csv']
    if model=='phys':
        from cbm_phys import phys
        return phys(panel,ARCH)
    sources=[Q/'runs/ch4n2'/str(i)/model/'pred.csv' for i in range(5)]
    values={c:[None]*6 for c in truth}
    for f,p in enumerate(sources):
        for row in read(p):
            c=row['sample_id']
            assert panel['folds'][c]==f==int(row['fold'])
            assert row['kind']==model and int(row['seed'])==1
            j=CBM.index(row['task'])
            assert values[c][j] is None
            assert float(row['truth'])==float(np.float32(truth[c][j])),(c,j)
            values[c][j]=float(row['prediction'])
    assert all((z is None)==(q is None) for c in truth for z,q in zip(values[c],truth[c]))
    return values,sources

def load_source(model,panel):
    values,sources=predictions(model,panel)
    data={c:values[c] for c in panel['ids']}
    assert all(len(q)==6 and None not in q for q in data.values())
    save(ROOT/(model+'_source.json'),dict(files={str(p):sha(p) for p in sources},panel=sha(ROOT/'frozen.json')))
    return data

def attempt(c,prop,model,q):
    folder=ROOT/'runs'/model
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/(c+'.deck')
    dest=folder/(c+'.json')
    checks=violations(q)
    record=dict(id=c,model=model,q=q,**checks,raw_bad=any(checks.values()),valid=False)
    if dest.exists():
        obj=json.loads(dest.read_bytes())
        if obj['q']==q and obj.get('sha') and sha(path)==obj['sha']:
            return obj
    start=time.monotonic()
    try:
        if checks['nonfinite'] or checks['nonpositive']:
            record['status']='raw_reject'
            record['q']=[v if math.isfinite(v) else str(v) for v in q]
        else:
            record['status']='fit_failure'
            diag={}
            sites,mae,rel=project([np.array([.1,1.,10.])]*2,np.array(q).reshape(2,3),True,diagnostics=diag)
            assert np.isfinite(sites).all() and np.min(sites)>0 and math.isfinite(rel)
            record.update(fit=diag,sites=sites,fit_mae=mae,fit_rmse=rel)
            obj=deck(BASE,*FIXED,prediction=dict(sites=sites,heat=[18.,12.]))
            d=obj['value0']
            ad=d['Adsorbent_Directory']['Adsorbents'][0]['value']
            ad['Name']=d['Bed']['Layers']['Layers'][0]['Name']=c
            put(ad['Density'],prop['rho']*.65)
            path.write_text(json.dumps(obj,allow_nan=False))
            record['status']='solver_failure'
            result=simulate(path)
            assert result['gas']=='Methane' and result['dt']==330
            record.update(result,status='valid' if result['valid'] else 'quality_failure')
    except Exception as error:
        record['error']=repr(error)
    record['seconds']=time.monotonic()-start
    save(dest,record)
    return record

def main():
    args=argparse.ArgumentParser()
    args.add_argument('--sources',nargs='+',choices=MODELS,default=MODELS)
    args.add_argument('--workers',type=int,choices=range(1,11),default=9)
    opts=args.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    ROOT.mkdir(exist_ok=True)
    panel=freeze()
    data={m:load_source(m,panel) for m in opts.sources}
    with ProcessPoolExecutor(opts.workers) as ex:
        jobs=[ex.submit(attempt,c,prop,m,qs[c]) for c,prop in panel['ids'].items() for m,qs in data.items()]
        for n,f in enumerate(as_completed(jobs),1):
            r=f.result()
            print(n,len(jobs),r['id'],r['model'],r['status'],r.get('error',''),round(r['seconds'],2))

if __name__=='__main__': main()
