"""4B endpoint verification, matched error analysis and feasible shortlist evaluation."""
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from coal_replay import (EXPORT, LOCK, MODELS, ROOT, SCENARIO, TEMPLATE, COAL, make_deck,
                         quality, table, verify_export, PRESSURES)
from process_audit import cost
from process_bed import A, R, read, sha, save, ptr, val

PRICES=(10,30,50)
COSTS=tuple(f'usd_t_{x}' for x in PRICES)
METRICS=('purity','recovery','work','productivity',*COSTS)
UNITS=dict(purity='pp',recovery='pp',work='kWh/tCO2',productivity='tCO2/(m3 d)',
           **{k:'USD/tCO2' for k in COSTS})
BOOT=5000
SEED=20261228

def classify(r,rule='both'):
    return r['purity']>=95 and (rule=='purity' or r['recovery']>=90)

def divide(a,b):
    return a/b if b else None

def raw_analysis(props,rows):
    # Aligned floats use the training precision. The oracle fit uses native labels.
    labels=json.loads((A/'clean_hmof.json').read_bytes())
    by_target={}
    for (c,k),r in rows.items():
        x=labels[c].get(k)
        if not r['truth']:
            assert not x or not math.isfinite(x),(c,k,x)
            continue
        assert float(np.float32(x))==float(r['truth'])
        for m in MODELS[1:]:
            by_target.setdefault((m,k),[]).append((float(r['truth']),float(r[m])))
    target=[]
    for (m,k),points in by_target.items():
        y,z=np.array(points).T
        target.append(dict(model=m,target=k,n=len(points),mae=np.abs(y-z).mean(),
                           r2=1-((y-z)**2).sum()/((y-y.mean())**2).sum()))
    panel=[]
    for m in MODELS[1:]:
        for name in ('CO2_q','CO2_heat','N2_q','N2_heat'):
            selected=[r for r in target if r['model']==m and r['target'].startswith(name+'_')]
            ref=next(r for r in read(EXPORT/'metrics.csv') if r['panel']==name and r['model']==m)
            metrics={k:np.mean([r[k] for r in selected]) for k in ('mae','r2')}
            assert all(math.isclose(v,float(ref[k]),abs_tol=1e-8) for k,v in metrics.items())
            panel.append(dict(model=m,panel=name,n_ids=selected[0]['n'],**metrics))
    table('upstream',panel)
    table('upstream_targets',target)
    raw=[]
    for m in MODELS:
        a=[quality(p[m]['raw']) for p in props.values()]
        neg=sum(x['nonpositive']>0 for x in a)
        decr=sum(x['co2_decrease']+x['n2_decrease']>0 for x in a)
        bad=sum(any(x.values()) for x in a)
        after=sum(any(quality(p[m]['q']).values()) for p in props.values())
        raw.append(dict(model=m,n=len(a),nonpositive_points=sum(x['nonpositive'] for x in a),
                        nonpositive_ids=neg,decreasing_ids=decr,any_bad_ids=bad,bad_rate=bad/len(a),
                        after_clamp_bad_ids=after))
    assert [(x['any_bad_ids'],x['nonpositive_points']) for x in raw[1:]]==[(0,0),(58,68)]
    table('raw_quality',raw)

def verify_fit(r):
    capacities,*aff=np.array(r['sites'])
    assert min(capacities)>0 and np.min(aff)>0
    residuals=[]
    for i,(p,q) in enumerate(zip(PRESSURES,[r['q'][:5],r['q'][5:]])):
        pred=np.array([sum(a*b*x/(1+b*x) for a,b in zip(capacities,aff[i])) for x in p])
        err=pred-q
        assert math.isclose(np.abs(err).mean(),r['fit_mae'][i],abs_tol=1e-12)
        residuals.extend(err/np.maximum(.02,q))
    assert math.isclose(np.sqrt(np.mean(np.square(residuals))),r['fit_rmse'],abs_tol=1e-12)

def verify_deck(path,c,prop,r):
    doc=json.loads(path.read_bytes())
    assert doc==make_deck(c,prop,r['sites'])
    d=doc['value0']
    assert val(d['Initial_Conditions'],'Initial_Pressure')==100000
    assert val(d['Initial_Conditions'],'Initial_Temperature')==298
    assert d['Bed']['Layers']['Layers'][0]['Domain']['Number_Of_Cells']==40
    steps=d['Cycle']['Step_List']
    assert [val(s,'Step_Time') for s in steps]==[50,110,40,115,50]
    for step in steps[:2]:
        stream=ptr(ptr(step['Bottom_Boundary_Condition'])['Boundary_Stream_List'][0])
        assert {z['key']:val(z,'value') for z in stream['value0']['Boundary_Mole_Fraction']}==dict(CarbonDioxide=.15,Nitrogen=.85)
    for i,side,p in [(2,'Top',8000),(3,'Bottom',1900),(4,'Top',100000)]:
        assert val(ptr(ptr(steps[i][side+'_Boundary_Condition'])['Boundary_Pressure']),'End_Value')==p
    ad=d['Adsorbent_Directory']['Adsorbents'][0]['value']
    assert ad['Name']==c and val(ad,'Density')==.65*prop['rho']
    src=ad['Adsorption_Source']
    assert [val(t,'value') for t in src['Heat_Of_Adsorption']]==[1000*h for h in prop['heat']]
    params=ptr(src['Isotherms'][0]['value'])['Isotherm_Params']
    for i,z in enumerate(params):
        a=z['value']
        for j in (1,2):
            cap=a.pop(f'IP_m{j}')['Value']
            b0=a.pop(f'IP_b{j}')['Value']
            u=val(a,f'IP_q{j}')
            assert cap==r['sites'][0][j-1]
            assert math.isclose(b0*math.exp(u/R/298)*1e5/(R*298),r['sites'][i+1][j-1],rel_tol=1e-10)
    # All other inputs must agree across sources within the ID.
    return d

def ledger_check(r):
    w=r['ledger']
    x=w['evac'][0]
    assert r['gas']=='CarbonDioxide' and r['dt']==365
    assert math.isclose(100*x/sum(w['evac'][:2]),r['purity'])
    assert math.isclose(100*x/w['feed'][0],r['recovery'])
    assert math.isclose(sum(t[2] for t in w.values())/(x*.04401*3600),r['work'])
    assert math.isclose(x*.04401*86.4/(r['volume']*365),r['productivity'])
    external=max(abs((w['feed'][i]-sum(w[k][i] for k in ('vent','blow','evac')))/w['feed'][i]) for i in range(2))
    assert math.isclose(external,r['external'],abs_tol=1e-12)
    if r['valid']:
        assert r['css'] and max(r[k] for k in ('external','internal','mb','eb'))<.01 and r['delta']<.1
        assert 0<r['purity']<=100 and 0<r['recovery']<=100 and min(r['work'],r['productivity'])>0

def decorate(r):
    r['raw_bad']=any(quality(r['raw']).values())
    if not r['valid']: return
    r['pass_95_90']=classify(r)
    tea=[cost(r['work'],r['productivity'],r['rho'],r['recovery'],price) for price in PRICES]
    r['tea_valid']=all(t['in_range'] for t in tea)
    if not r['tea_valid']: return
    for k,t in zip(COSTS,tea):
        assert math.isclose(t['usd_t'],sum(t[q] for q in ('capital','inventory','power','fixed')))
        r[k]=t['usd_t']
    assert math.isclose(2*r['usd_t_30'],r['usd_t_10']+r['usd_t_50'])

def collect():
    expected,meta,rows,preds=verify_export()
    panel=json.loads((ROOT/'panel.json').read_bytes())
    assert panel['export']==LOCK and panel['scenario']==SCENARIO and panel['template']==sha(TEMPLATE)
    props=panel['ids']
    assert props.keys()==expected.keys()
    raw_analysis(props,rows)
    files=[]; detail=[]; data={m:{} for m in MODELS}
    for c,prop in props.items():
        assert prop['family']==meta[c]['group'] and prop['cif']==meta[c]['sha256']
        assert all(prop[m]==preds[m][c] for m in MODELS[1:])
        assert all(float(np.float32(x))==float(rows[c,k]['truth']) for k,x in zip(COAL,prop['oracle']['q']))
        base=None
        for m in MODELS:
            p=ROOT/'runs'/m/(c+'.json')
            files.append(p)
            r=json.loads(p.read_bytes())
            assert r['id']==c and r['model']==m and r['q']==prop[m]['q'] and r['raw']==prop[m]['raw']
            if 'sites' in r:
                verify_fit(r)
                d=p.with_suffix('.deck')
                control=verify_deck(d,c,prop,r)
                if base is None: base=control
                assert base==control
                files.append(d)
            if 'sha' in r:
                assert sha(d)==r['sha']
                ledger_check(r)
            decorate(r)
            data[m][c]=r
            v=dict(id=c,model=m,family=prop['family'],crystal_density=prop['rho'],
                   co2_heat=prop['heat'][0],n2_heat=prop['heat'][1],n2_fallback=prop['fallback'],
                   **quality(r['raw']),fit_converged=r.get('fit',{}).get('converged'),
                   fit_nfev=r.get('fit',{}).get('nfev'),**dict(zip(COAL,r['raw'])))
            for k in ('raw_bad','fit_rmse','status','valid','tea_valid','pass_95_90',*METRICS,
                      'cycles','css','external','internal','mb','eb','delta','sha','error'):
                v[k]=r.get(k)
            detail.append(v)
    table('process',detail)
    return props,data,files

def confusion(ids,ref,pred,rule):
    true={c for c in ids if classify(ref[c],rule)}
    chosen={c for c in ids if classify(pred[c],rule)}
    tp,fp,fn=len(chosen&true),len(chosen-true),len(true-chosen)
    tn=len(ids)-tp-fp-fn
    recall=divide(tp,tp+fn)
    specificity=divide(tn,tn+fp)
    return dict(target=rule,n=len(ids),oracle_hits=len(true),predicted_hits=len(chosen),
                tp=tp,fp=fp,fn=fn,tn=tn,accuracy=divide(tp+tn,len(ids)),recall=recall,
                specificity=specificity,precision=divide(tp,tp+fp),f1=divide(2*tp,2*tp+fp+fn),
                balanced_accuracy=None if None in (recall,specificity) else (recall+specificity)/2,
                fp_ids='|'.join(sorted(chosen-true)),fn_ids='|'.join(sorted(true-chosen)))

def selection(ids,ref,pred,key,k,constrained=True):
    def ranking(data):
        return sorted((c for c in ids if key in data[c] and data[c]['valid'] and
                       (not constrained or classify(data[c]))),key=lambda c:(data[c][key],c))
    target=ranking(ref)
    picks=ranking(pred)[:k]
    verified=[c for c in target if c in picks]
    winner=verified[0] if verified else None
    best=target[0] if target else None
    overlap=len(set(target[:k])&set(picks))
    regret=ref[winner][key]-ref[best][key] if winner else None
    return dict(metric=key,units=UNITS[key],constraint='95_90' if constrained else 'none',k=k,
                oracle_hits=len(target),oracle_best=best,oracle_min=ref[best][key] if best else None,
                proposed='|'.join(picks),proposed_n=len(picks),feasible_n=len(verified),
                best_verified=winner,true_rank=target.index(winner)+1 if winner else None,
                verified_value=ref[winner][key] if winner else None,topk_overlap=overlap,
                recall_at_k=divide(overlap,min(k,len(target))),regret=regret,
                regret_pct=100*regret/ref[best][key] if winner else None,
                status='no_oracle_hit' if not best else 'abstain' if not picks else
                       'infeasible' if not winner else 'feasible')

def stats(ids,ref,pred,key):
    y,z=[np.array([data[c][key] for c in ids]) for data in (ref,pred)]
    e=z-y
    rho=float(spearmanr(y,z).statistic) if min(len(set(y)),len(set(z)))>1 else None
    return dict(metric=key,units=UNITS[key],n=len(ids),mae=abs(e).mean(),medae=np.median(abs(e)),
                bias=e.mean(),rmse=np.sqrt(np.mean(e**2)),p95_abs=np.quantile(abs(e),.95),
                max_abs=max(abs(e)),worst_id=ids[np.argmax(abs(e))],spearman=rho)

def paired(ids,props,data,key):
    families=sorted({props[c]['family'] for c in ids})
    totals=np.zeros((len(families),3))
    ref,a,b=[data[m] for m in MODELS]
    for c in ids:
        idx=families.index(props[c]['family'])
        totals[idx]+=[1,abs(a[c][key]-ref[c][key]),abs(b[c][key]-ref[c][key])]
    # Draw families with replacement, retaining all IDs within the sampled blocks.
    n=len(families)
    draws=np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),size=BOOT)@totals
    err=(draws[:,1]-draws[:,2])/draws[:,0]
    ci=np.quantile(err,[.025,.975]) if n>1 else (None,None)
    size,phys,spb=totals.sum(axis=0)
    macro=(totals[:,1]-totals[:,2])/totals[:,0]
    return dict(metric=key,units=UNITS[key],n=len(ids),families=n,phys_mae=phys/size,spb_mae=spb/size,
                delta=(phys-spb)/size,ci_low=ci[0],ci_high=ci[1],family_equal_delta=np.mean(macro),
                phys_better_families=int((macro<0).sum()),spb_better_families=int((macro>0).sum()),
                phys_reduction_pct=100*(1-phys/spb) if spb else None)

def breakdown(props,data):
    failures=[]; residuals=[]; coverage=[]
    for m,rows in data.items():
        counts=Counter(r['status'] for r in rows.values())
        failures.append(dict(model=m,n=len(rows),raw_bad=sum(r['raw_bad'] for r in rows.values()),
            fit_failed=counts['fit_failure'],fit_failed_rate=counts['fit_failure']/len(rows),
            budget_exhausted=sum(r.get('fit',{}).get('converged') is False for r in rows.values()),
            fit_rmse_gt10pct=sum(r.get('fit_rmse',0)>.10 for r in rows.values()),
            solver_failed=counts['solver_failure'],quality_failed=counts['quality_failure'],
            valid=counts['valid'],tea_valid=sum(r.get('tea_valid',False) for r in rows.values()),
            hits=sum(r.get('pass_95_90',False) for r in rows.values()),
            failed_ids='|'.join(c for c,r in rows.items() if not r['valid'])))
        if m=='oracle': continue
        for c,r in rows.items():
            ref=data['oracle'][c]
            paired_ok=ref['valid'] and r['valid']
            residuals.append(dict(id=c,model=m,family=props[c]['family'],paired=paired_ok,
                  raw_bad=r['raw_bad'],**{k+'_error':r[k]-ref[k] if paired_ok and k in r and k in ref
                                         else None for k in METRICS}))
        for rule in ('both','purity'):
            truth={c for c,r in data['oracle'].items() if r['valid']}
            for policy in ('export','reject_raw_bad'):
                use={c for c in truth if rows[c]['valid'] and (policy=='export' or not rows[c]['raw_bad'])}
                misses=truth-use
                coverage.append(dict(model=m,policy=policy,oracle_n=len(truth),abstain=len(misses),
                     abstain_positive=sum(classify(data['oracle'][c],rule) for c in misses),
                     **confusion(use,data['oracle'],rows,rule)))
    table('failures',failures)
    table('residuals',residuals)
    table('coverage',coverage)

def analyze(props,data):
    breakdown(props,data)
    ref=data['oracle']
    common=sorted(c for c in props if all(data[m][c]['valid'] for m in MODELS))
    raw_ok=[c for c in common if not any(data[m][c]['raw_bad'] for m in MODELS[1:])]
    strict=[c for c in common if all(data[m][c]['fit']['converged'] for m in MODELS)]
    samples=dict(common=common,raw_clean=raw_ok,raw_violation=[c for c in common if c not in raw_ok],
                 converged=strict,clean_converged_10=[c for c in strict if c in raw_ok and
                      all(data[m][c]['fit_rmse']<=.10 for m in MODELS)],
                 known_heat=[c for c in common if not props[c]['fallback']],
                 fallback=[c for c in common if props[c]['fallback']],
                 oracle_pass=[c for c in common if classify(ref[c])])
    metrics=[]; labels=[]; ranks=[]; diffs=[]; bygroup=[]
    for name,ids in samples.items():
        for k in METRICS:
            chosen=[c for c in ids if all(k in data[m][c] for m in MODELS)]
            if not chosen: continue
            diffs.append(dict(sample=name,**paired(chosen,props,data,k)))
            for m in MODELS[1:]:
                metrics.append(dict(sample=name,model=m,**stats(chosen,ref,data[m],k)))
                if name=='common':
                    for g in sorted({props[c]['family'] for c in chosen}):
                        sub=[c for c in chosen if props[c]['family']==g]
                        bygroup.append(dict(family=g,model=m,**stats(sub,ref,data[m],k)))
        for m in MODELS[1:]:
            pred=data[m]
            for rule in ('both','purity'):
                labels.append(dict(sample=name,model=m,**confusion(ids,ref,pred,rule)))
            for key in ('work',*COSTS):
                subset=[c for c in ids if all(key in data[a][c] for a in MODELS)]
                for k in (1,3,5,10):
                    for condition in (True,False):
                        ranks.append(dict(sample=name,model=m,n=len(subset),
                            **selection(subset,ref,pred,key,k,condition)))
    # Include all oracle-valid candidates for a coverage-sensitive decision.
    for m in MODELS[1:]:
        pred=data[m]
        reject={c:dict(r,valid=r['valid'] and not r['raw_bad']) for c,r in pred.items()}
        for key in METRICS:
            truth=[c for c,r in ref.items() if r['valid'] and key in r]
            pair=[c for c in truth if pred[c]['valid'] and key in pred[c]]
            if pair: metrics.append(dict(sample='pair',model=m,**stats(pair,ref,pred,key)))
            if key in ('work',*COSTS):
                for k in (1,3,5,10):
                    ranks.append(dict(sample='oracle_available',model=m,n=len(truth),
                                      **selection(truth,ref,pred,key,k)))
                    ranks.append(dict(sample='reject_raw_bad',model=m,n=len(truth),
                                      **selection(truth,ref,reject,key,k)))
    for name,rows in [('metrics',metrics),('classification',labels),('ranking',ranks),
                      ('paired',diffs),('families',bygroup)]:
        table(name,rows)
    # Post hoc influence analysis. Keep every valid case in the primary metrics.
    influence=[]
    for family in [None,*sorted({props[c]['family'] for c in common})]:
        kept=[c for c in common if props[c]['family']!=family]
        for key in METRICS:
            ids=[c for c in kept if all(key in data[m][c] for m in MODELS)]
            if not ids: continue
            bad={c for c in ids if any(data[m][c]['raw_bad'] for m in MODELS[1:])}
            for m in MODELS[1:]:
                errors={c:abs(data[m][c][key]-ref[c][key]) for c in ids}
                total=sum(errors.values())
                influence.append(dict(omitted_family=family,model=m,metric=key,n=len(ids),
                    raw_violation_n=len(bad),mae=total/len(ids),
                    raw_violation_error_share=divide(sum(errors[c] for c in sorted(bad)),total),
                    worst_five_error_share=divide(sum(sorted(errors.values())[-5:]),total)))
    table('influence',influence)

def write_manifest(root,files):
    paths=sorted([*root.glob('*.json'),*root.glob('*.csv'),*files])
    assert len(set(paths))==len(paths)
    tmp=root/'SHA256SUMS.part'
    tmp.write_text(''.join(f'{sha(f)}  {f.relative_to(root)}\n' for f in paths))
    tmp.replace(root/'SHA256SUMS')

def finish(props,data,files):
    import skarstrom, scipy
    assert skarstrom.__version__=='0.26.1'
    binary,=Path(skarstrom.__file__).parent.glob('_core*.so')
    base=Path(__file__).resolve().parents[1]
    code=['scripts/process_audit.sh','src/families.py','src/process_bed.py','src/process_audit.py',
          'src/process_regret.py','src/coal_replay.py','src/coal_metrics.py','tests/test_coal_replay.py']
    valid=[r for d in data.values() for r in d.values() if r['valid']]
    keys=['external','internal','mb','eb','delta']
    common=[c for c in props if all(data[m][c]['valid'] for m in MODELS)]
    info=dict(skarstrom=skarstrom.__version__,binary=str(binary),binary_sha256=sha(binary),
        numpy=np.__version__,scipy=scipy.__version__,code_sha256={p:sha(base/p) for p in code},
        export_root=str(EXPORT),export_manifest_sha256=LOCK,template_sha256=sha(TEMPLATE),
        inputs={str(p):sha(p) for p in (A/'splits.csv',A/'clean_hmof.json')},
        seed=1,supervised_split=[4996,200,200],families=[3,1,12],
        pretraining='SpbNet uses a pretrained backbone of unknown pretraining membership. Phys starts from scratch.',
        temperature_K=298,feed_CO2=.15,pressures_bar=[1,.08,.019],times_s=[160,40,115,50],
        cells=40,flow_factor=3.42,particle_density_factor=.65,
        heat='Shared label CO2 at 0.1 bar and N2 at 0.9 bar, N2 missing fallback 12.2014 kJ/mol',
        n2_fallback_n=sum(r['fallback'] for r in props.values()),work='kWh/tCO2',
        cost='2022 USD/tCO2 captured. Power 0.08 USD/kWh. Sorbent 10, 30 and 50 USD/kg.',
        solver_attempts=sum('sites' in r for d in data.values() for r in d.values()),
        valid=len(valid),common=len(common),common_families=len({props[c]['family'] for c in common}),
        maxima_valid={k:max(r[k] for r in valid) for k in keys},
        bootstrap=dict(seed=SEED,draws=BOOT,method='percentile, paired families with replacement'),
        sample_note='common uses all valid triples. Cost requires in-range TEA. raw_clean requires both prediction curves physically admissible before clamping. oracle_available counts failed predictions as abstentions.',
        fit='Positive shared sites. Same three starts and 220 evaluations each. Best finite fit retained. Error divided by max(0.02, loading).',
        ranking='Rank predicted passes by objective. Regret uses best oracle-verified feasible pick in top k. Undefined if none.')
    save(ROOT/'run_info.json',info)
    write_manifest(ROOT,files)
    print('verified',len(files),'files',info['valid'],'valid',len(common),'common',info['maxima_valid'])

if __name__=='__main__':
    props,data,files=collect()
    analyze(props,data)
    finish(props,data,files)
