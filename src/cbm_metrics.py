"""Metrics on the common valid subset, pairwise coverage, and real selection losses."""
import json
import math
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from cbm_replay import (ROOT, CBM, MODELS, FIXED, TEMPLATE, LOCKS, predictions,
                        violations, table)
from process_bed import sha, save, val, ptr, R, O

METRICS=('purity','recovery','work')
TARGETS=('double90','purity90')
SEED=20261228
N_BOOT=5000

def classify(x,rule):
    return bool(x['purity']>=90 and (rule=='purity90' or x['recovery']>=90))

def divide(x,y):
    return x/y if y else None

def classification(ids,oracle,pred,rule):
    true={c for c in ids if classify(oracle[c],rule)}
    chosen={c for c in ids if classify(pred[c],rule)}
    tp=len(chosen&true)
    fp=len(chosen-true)
    fn=len(true-chosen)
    tn=len(ids)-tp-fp-fn
    return dict(target=rule,n=len(ids),oracle_hits=len(true),predicted_hits=len(chosen),
                tp=tp,fp=fp,fn=fn,tn=tn,accuracy=divide(tp+tn,len(ids)),
                precision=divide(tp,tp+fp),recall=divide(tp,tp+fn),specificity=divide(tn,tn+fp),
                f1=divide(2*tp,2*tp+fp+fn),fp_ids='|'.join(sorted(chosen-true)),
                fn_ids='|'.join(sorted(true-chosen)))

def order(row,criterion):
    if criterion=='margin': return -min(row['purity'],row['recovery'])
    if criterion=='work' or criterion in TARGETS: return row['work']
    return -row[criterion]

def selection(ids,oracle,pred,criterion,k):
    # Conditional work regret is undefined when a shortlist contains no feasible pick.
    def rank(data):
        eligible=[c for c in ids if criterion not in TARGETS or classify(data[c],criterion)]
        return sorted(eligible,key=lambda c:(order(data[c],criterion),c))
    target=rank(oracle)
    proposed=rank(pred)[:k]
    shortlist=set(proposed)&set(target)
    winner=next((c for c in target if c in shortlist),None)
    reference=target[0] if target else None
    overlap=len(set(target[:k]) & set(proposed))
    best=order(oracle[winner],criterion)-order(oracle[reference],criterion) if winner else None
    return dict(criterion=criterion,k=k,oracle_top=reference,predicted='|'.join(proposed),
                proposed_n=len(proposed),oracle_available=len(target),topk_overlap=overlap,
                recall_at_k=divide(overlap,min(k,len(target))),realized_pick=winner,
                feasible_proposed=len(shortlist),best_true_rank=target.index(winner)+1 if winner else None,
                regret=best,unit='kWh/Nm3' if criterion in (*TARGETS,'work') else 'pp',
                outcome='no_oracle_hit' if not target else 'abstain' if not proposed else
                        'infeasible' if not winner else 'feasible')

def bootstrap(ids,props):
    # Sample whole family blocks. Keep the original number of families in each fold.
    ids=sorted(ids)
    groups=sorted({(props[c]['fold'],props[c]['group']) for c in ids})
    rng=np.random.default_rng(SEED)
    chunks=[]
    for fold in sorted({f for f,_ in groups}):
        n=sum(f==fold for f,_ in groups)
        chunks.append(rng.multinomial(n,np.full(n,1/n),size=N_BOOT))
    w=np.concatenate(chunks,axis=1)
    weights=w[:,[groups.index((props[c]['fold'],props[c]['group'])) for c in ids]]
    return weights/weights.sum(axis=1,keepdims=True)

def error_table(ids,oracle,pred,spb,weights):
    result=dict(n=len(ids))
    for key in METRICS:
        y,x,z=[np.array([data[c][key] for c in ids]) for data in (oracle,pred,spb)]
        err=abs(x-y)
        delta=err-abs(z-y)
        ci=np.quantile(weights@err,[.025,.975])
        dci=np.quantile(weights@delta,[.025,.975])
        rho=float(spearmanr(x,y).statistic) if min(len(set(x)),len(set(y)))>1 else None
        result.update({key+'_'+k:v for k,v in dict(mae=err.mean(),bias=(x-y).mean(),
                        rho=rho,ci_low=ci[0],ci_high=ci[1],delta_spb=delta.mean(),
                        delta_low=dci[0],delta_high=dci[1]).items()})
    return result

def validate_deck(path,r,prop):
    assert sha(path)==r['sha']
    d=json.loads(path.read_bytes())['value0']
    layer=d['Bed']['Layers']['Layers'][0]
    assert layer['Domain']['Number_Of_Cells']==40
    assert val(d['Initial_Conditions'],'Initial_Pressure')==1e6
    assert val(d['Initial_Conditions'],'Initial_Temperature')==298
    steps=d['Cycle']['Step_List']
    assert [val(s,'Step_Time') for s in steps]==[50,75,35,120,50]
    for s in steps[:2]:
        inlet=ptr(ptr(s['Bottom_Boundary_Condition'])['Boundary_Stream_List'][0])
        assert [val(x,'value') for x in inlet['value0']['Boundary_Mole_Fraction']]==[.5,.5]
    for i,side,p in [(2,'Top',190000),(3,'Bottom',10000)]:
        assert val(ptr(ptr(steps[i][side+'_Boundary_Condition'])['Boundary_Pressure']),'End_Value')==p
    ad=d['Adsorbent_Directory']['Adsorbents'][0]['value']
    assert ad['Name']==prop['id']==layer['Name']
    assert val(ad,'Density')==.65*prop['rho']
    src=ad['Adsorption_Source']
    assert [val(v,'value') for v in src['Heat_Of_Adsorption']]==[18000,12000]
    params=ptr(src['Isotherms'][0]['value'])['Isotherm_Params']
    assert [z['key'] for z in params]==['Methane','Nitrogen']
    for i,z in enumerate(params):
        a=z['value']
        for j in (1,2):
            cap=a.pop(f'IP_m{j}')['Value']
            b0=a.pop(f'IP_b{j}')['Value']
            u=val(a,f'IP_q{j}')
            assert cap==r['sites'][0][j-1]
            assert math.isclose(b0*math.exp(u/R/298)*1e5/(R*298),r['sites'][i+1][j-1],rel_tol=1e-10)
    # Only fitted capacities and affinities may change among five sources per material.
    return hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()

def verify_ledger(r):
    w=r['ledger']
    x=w['evac'][0]
    assert math.isclose(100*x/sum(w['evac'][:2]),r['purity'])
    assert math.isclose(100*x/w['feed'][0],r['recovery'])
    assert math.isclose(sum(t[2] for t in w.values())/3.6e6/(x*R*273.15/101325),r['work'])
    assert r['dt']==330 and r['gas']=='Methane'
    if r['valid']:
        assert r['css'] and max(r[k] for k in ('mb','eb','internal','external'))<.01
        assert r['delta']<.1 and 0<r['purity']<=100 and 0<r['recovery']<=100 and r['work']>0

def collect():
    panel=json.loads((ROOT/'frozen.json').read_bytes())
    props=panel['ids']
    assert all(sha(p)==v for p,v in LOCKS.items()) and panel['template']==sha(TEMPLATE)
    assert len(props)==40 and len({r['group'] for r in props.values()})==37
    assert Counter(r['fold'] for r in props.values())=={i:8 for i in range(5)}
    out={}; raw=[]; detail=[]; control={}; records=[]
    for m in MODELS:
        provenance=json.loads((ROOT/(m+'_source.json')).read_bytes())
        assert provenance['panel']==sha(ROOT/'frozen.json')
        values,sources=predictions(m,panel)
        assert provenance['files']=={str(p):sha(p) for p in sources}
        complete=[c for c,q in panel['truth'].items() if None not in q]
        flags={c:violations(values[c]) for c in complete}
        for name,ids in [('oof_complete',complete),('panel40',props),
                         ('original15',[c for c in props if props[c]['original']])]:
            n_bad=sum(any(flags[c].values()) for c in ids)
            raw.append(dict(model=m,scope=name,n=len(ids),bad=n_bad,fraction=n_bad/len(ids),
                            **{k:sum(flags[c][k] for c in ids) for k in flags[complete[0]]}))
        out[m]={}
        for c,prop in props.items():
            p=ROOT/'runs'/m/(c+'.json')
            r=json.loads(p.read_bytes())
            assert r['model']==m and r['id']==c and r['q']==values[c]
            assert all(r[k]==v for k,v in flags[c].items())
            records.append(p)
            if 'sha' in r:
                path=p.with_suffix('.deck')
                fingerprint=validate_deck(path,r,prop)
                assert control.setdefault(c,fingerprint)==fingerprint
                verify_ledger(r)
                records.append(path)
            out[m][c]=r
            v=dict(id=c,model=m,fold=prop['fold'],group=prop['group'],original=prop['original'],
                   **dict(zip(CBM,r['q'])),**flags[c],raw_bad=r['raw_bad'],status=r['status'],
                   fit_converged=r.get('fit',{}).get('converged'),fit_nfev=r.get('fit',{}).get('nfev'))
            for k in ['fit_rmse','valid','purity','recovery','work','productivity','css','cycles',
                      'external','internal','mb','eb','delta','lpp_J','sha','error']:
                v[k]=r.get(k)
            for rule in TARGETS: v[rule]=classify(r,rule) if r['valid'] else None
            detail.append(v)
    table('raw_quality',raw); table('process',detail)
    return props,out,records

def analyze(props,data):
    metrics=[]; labels=[]; decisions=[]; failures=[]; residuals=[]
    oracle=data['oracle']
    for m,rows in data.items():
        failures.append(dict(model=m,n=len(rows),raw_bad=sum(r['raw_bad'] for r in rows.values()),
            raw_reject=sum(r['status']=='raw_reject' for r in rows.values()),
            fit_failure=sum(r['status']=='fit_failure' for r in rows.values()),
            fit_budget_exhausted=sum(r.get('fit',{}).get('converged') is False for r in rows.values()),
            fit_rmse_gt_10pct=sum(r.get('fit_rmse',0)>.10 for r in rows.values()),
            solver_failure=sum(r['status']=='solver_failure' for r in rows.values()),
            quality_failure=sum(r['status']=='quality_failure' for r in rows.values()),
            valid=sum(r['valid'] for r in rows.values()),
            failed_ids='|'.join(c for c,r in rows.items() if not r['valid'])))
        for c,r in rows.items():
            if m=='oracle': continue
            paired=oracle[c]['valid'] and r['valid']
            residuals.append(dict(id=c,model=m,original=props[c]['original'],paired=paired,
                **{k+'_error':r[k]-oracle[c][k] if paired else None for k in METRICS}))
    prior={props[c]['group'] for c in ('IXURID_clean','DIWNAA_clean','PIDMEV01_clean')}
    for scope,keep in [('panel40',set(props)),('original15',{c for c in props if props[c]['original']}),
                       ('exclude_prior_groups',{c for c in props if props[c]['group'] not in prior}),
                       ('added25',{c for c in props if not props[c]['original']})]:
        for sample in ['common','pair','strict_fit','strict_fit10']:
            for m in MODELS[1:]:
                models=['oracle',m] if sample=='pair' else MODELS
                ids=sorted(c for c in keep if all(data[k][c]['valid'] and
                           (not sample.startswith('strict_fit') or
                            (not data[k][c]['raw_bad'] and data[k][c]['fit']['converged'])) and
                           (sample!='strict_fit10' or data[k][c]['fit_rmse']<=.1)
                           for k in models))
                if not ids: continue
                meta=dict(scope=scope,sample=sample,model=m,requested=len(keep),
                          groups=len({props[c]['group'] for c in ids}),omitted='|'.join(sorted(keep-set(ids))))
                pred=data[m]
                comparison=data['spb_multi'] if sample!='pair' else pred
                err=error_table(ids,oracle,pred,comparison,bootstrap(ids,props))
                if sample=='pair': err={k:v for k,v in err.items() if '_delta_' not in k}
                metrics.append({**meta,**err})
                for rule in TARGETS:
                    labels.append({**meta,**classification(ids,oracle,pred,rule)})
                for k in (1,3,5):
                    for criterion in (*TARGETS,*METRICS,'margin'):
                        decisions.append({**meta,**selection(ids,oracle,pred,criterion,k)})
    for name,rows in [('failures',failures),('residuals',residuals),('metrics',metrics),
                      ('classification',labels),('ranking',decisions)]:
        table(name,rows)

def manifest(data,records):
    import scipy, skarstrom
    assert skarstrom.__version__=='0.26.1'
    binary,=Path(skarstrom.__file__).parent.glob('_core*.so')
    matches=[]
    for p in sorted((O/'checkgas').glob('*.json')):
        old=json.loads(p.read_bytes())
        s=old['spec']
        if s[1] not in data['oracle'] or s[2:-1]!=FIXED or s[-1]['heat']!=[18,12]: continue
        r=data['oracle'][s[1]]
        diff={k:r[k]-old[k] for k in METRICS}
        assert all(abs(v)<1e-8 for v in diff.values()),diff
        matches.append(dict(id=s[1],path=str(p),sha256=sha(p),**diff))
    assert len(matches)==3
    table('prior_deltas',matches)
    root=Path(__file__).resolve().parents[1]
    code=['scripts/process_audit.sh','src/process_bed.py','src/process_regret.py','src/cbm_replay.py',
          'src/cbm_metrics.py','src/cbm_phys.py','src/families.py','tests/test_cbm_replay.py']
    info=dict(skarstrom=skarstrom.__version__,binary=str(binary),binary_sha256=sha(binary),
              numpy=np.__version__,scipy=scipy.__version__,source_sha256={p:sha(root/p) for p in code},
              solver_input=FIXED,feed_ch4=.5,temperature_K=298,heat_kJ_mol=[18,12],
              density_factor=.65,units=dict(purity='%',recovery='%',work='kWh/Nm3 CH4 (273.15 K, 101325 Pa)'),
              bootstrap=dict(seed=SEED,replicates=N_BOOT,method='resample families within each fold'),
              seed=1,models=dict(pore='PoreCavNet-Geo',spb_multi='SpbNet multi-task',
                                 lightgbm='LightGBM',phys='PoreCavNet-Phys',oracle='label EDSL'))
    save(ROOT/'run_info.json',info)
    files=sorted([*ROOT.glob('*.csv'),*ROOT.glob('*.json'),*records])
    (ROOT/'SHA256SUMS').write_text(''.join(f'{sha(f)}  {f.relative_to(ROOT)}\n' for f in files))

if __name__=='__main__':
    props,data,records=collect()
    analyze(props,data)
    manifest(data,records)
    print('validated',len(props),'materials',len(data),'sources',len(records),'raw files')
