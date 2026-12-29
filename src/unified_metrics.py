"""Verify and evaluate each Unified training budget in an independent output tree."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from coal_metrics import (BOOT, SEED, COSTS, METRICS, classify, confusion, decorate, ledger_check,
                          selection, stats, verify_deck, verify_fit, write_manifest)
from coal_replay import table, quality
from process_bed import ptr, val, R
from unified_replay import (BASE_SHA, COAL, HEATS, MODELS, OLD, PHASES, ROOT, SPB,
                            UP, UP_SHA, prepare, prop_for, read, save, sha)

def path_for(phase,m,c):
    folder=OLD if m=='oracle' or (m==SPB and phase=='uptake') else ROOT/phase
    return folder/'runs'/m/(c+'.json')

def thermal_control(deck,p):
    # verify_deck already checked all four capacities and four zero-T prefactors.
    src=deck['Adsorbent_Directory']['Adsorbents'][0]['value']['Adsorption_Source']
    heats=src.pop('Heat_Of_Adsorption')
    params=ptr(src['Isotherms'][0]['value'])['Isotherm_Params']
    for z,heat,h in zip(params,heats,p['heat'],strict=True):
        assert val(heat,'value')==1000*h
        for j in (1,2):
            assert z['value'].pop('IP_q'+str(j))['Value']==1000*h-R*298
    return deck

def collect(phase,props):
    root=ROOT/phase
    done=json.loads((root/'complete.json').read_bytes())
    assert done['panel']==sha(ROOT/'panel.json') and done['n']==(400 if phase=='uptake' else 600)
    data={m:{} for m in ('oracle',SPB,*MODELS)}
    sources={}; files=[]
    for c,prop in props.items():
        base=None
        for model in data:
            p=prop_for(prop,model,phase)
            path=path_for(phase,model,c)
            r=json.loads(path.read_bytes())
            assert r['id']==c and r['model']==model
            assert r['q']==p[model]['q'] and r['raw']==p[model]['raw']
            paths=[path]
            if 'sites' in r:
                verify_fit(r)
                deck=path.with_suffix('.deck')
                control=verify_deck(deck,c,p,r)
                if phase=='predicted_heat':
                    control=thermal_control(control,p)
                    if model!='oracle':
                        first=json.loads(path_for('uptake',model,c).read_bytes())
                        assert all(first[k]==r[k] for k in ('sites','q','raw','fit_rmse'))
                if base is None: base=control
                assert base==control
                paths.append(deck)
            if 'sha' in r:
                assert sha(deck)==r['sha']
                ledger_check(r)
            if path.is_relative_to(OLD):
                for f in paths: sources[str(f)]=sha(f)
            else: files.extend(paths)
            decorate(r)
            data[model][c]=r
    assert len(files)==2*done['n'] and len(sources)==(800 if phase=='uptake' else 400)
    save(root/'reused_sha256.json',sources)
    return data,files

def original_panel():
    rows=read(OLD/'process.csv')
    valid={m:{r['id'] for r in rows if r['model']==m and r['valid']=='True'} for m in ('oracle',SPB)}
    common=valid['oracle']&valid[SPB]
    clean=common&{r['id'] for r in rows if r['model']==SPB and r['raw_bad']=='False'}
    assert len(common)==198 and len(clean)==142
    return common,clean

def subsets(props,data):
    old,clean=original_panel()
    valid={c for c in props if all(d[c]['valid'] for d in data.values())}
    common=old&valid
    known={c for c in valid if not props[c]['fallback']}
    strict={c for c in valid if all(d[c]['fit']['converged'] and d[c]['fit_rmse']<=.10 for d in data.values())}
    return {name:sorted(s) for name,s in dict(common=common,raw_clean=clean&valid,
        violation=common-clean,known_heat=common&known,clean_known_heat=clean&valid&known,
        oracle_pass={c for c in common if classify(data['oracle'][c])},
        strict=clean&strict,all_valid=valid).items()}

def paired(ids,props,diffs):
    groups=sorted({props[c]['family'] for c in ids})
    n=len(groups)
    totals=np.zeros((n,2))
    for c,d in zip(ids,diffs,strict=True):
        totals[groups.index(props[c]['family'])]+=[1,d]
    weights=np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),size=BOOT)
    sampled=weights@totals
    bounds=np.quantile(sampled[:,1]/sampled[:,0],[.025,.975]) if n>1 else [None,None]
    macro=totals[:,1]/totals[:,0]
    loo=(totals[:,1].sum()-totals[:,1])/(len(ids)-totals[:,0]) if n>1 else [None]
    return dict(n=len(ids),families=n,delta=float(np.mean(diffs)),ci_low=bounds[0],ci_high=bounds[1],
                family_equal_delta=macro.mean(),unified_lower_families=int(sum(macro<0)),
                spb_lower_families=int(sum(macro>0)),leave_one_min=min(loo),leave_one_max=max(loo))

def details(phase,props,data,dest):
    failures=[]; detail=[]; coverage=[]
    for m,rows in data.items():
        counts=Counter(r['status'] for r in rows.values())
        failures.append(dict(model=m,n=len(rows),raw_bad=sum(r['raw_bad'] for r in rows.values()),
            nonpositive_points=sum(r['nonpositive'] for r in rows.values()),
            fit_failed=counts['fit_failure'],budget_exhausted=sum(r.get('fit',{}).get('converged') is False for r in rows.values()),
            fit_rmse_gt10pct=sum(r.get('fit_rmse',0)>.10 for r in rows.values()),
            solver_failed=counts['solver_failure'],quality_failed=counts['quality_failure'],
            valid=counts['valid'],tea_valid=sum(r.get('tea_valid',False) for r in rows.values()),
            hits=sum(r.get('pass_95_90',False) for r in rows.values()),
            failed_ids='|'.join(c for c,r in rows.items() if not r['valid'])))
        if m!='oracle':
            truth={c for c,r in data['oracle'].items() if r['valid']}
            use={c for c in truth if rows[c]['valid']}
            coverage.append(dict(model=m,oracle_n=len(truth),abstain=len(truth-use),
                abstain_positive=sum(classify(data['oracle'][c]) for c in truth-use),
                **confusion(use,data['oracle'],rows,'both')))
        for c,r in rows.items():
            p=prop_for(props[c],m,phase)
            v=dict(id=c,family=p['family'],model=m,reference_n2_fallback=p['fallback'],
                   heat_source='prediction' if phase=='predicted_heat' and m!='oracle' else 'reference',
                   **dict(zip(HEATS,p['heat'])),**dict(zip(COAL,r['raw'])),**quality(r['raw']),
                   fit_converged=r.get('fit',{}).get('converged'),fit_nfev=r.get('fit',{}).get('nfev'))
            for k in ('raw_bad','fit_rmse','status','valid','tea_valid','pass_95_90',*METRICS,
                      'cycles','css','external','internal','mb','eb','delta','sha','error'):
                v[k]=r.get(k)
            detail.append(v)
    for name,rows in [('process',detail),('failures',failures),('coverage',coverage)]:
        table(name,rows,dest)

def compare(props,data,model,dest):
    ref,u,s=data['oracle'],data[model],data[SPB]
    samples=subsets(props,data)
    membership=[dict(id=c,family=props[c]['family'],**{name:c in ids for name,ids in samples.items()})
                for c in sorted(props)]
    table('membership',membership,dest)
    metrics=[]; decisions=[]; labels=[]; deltas=[]; families=[]
    for name,ids in samples.items():
        if not ids: continue
        for key in METRICS:
            kept=[c for c in ids if all(key in d[c] for d in data.values())]
            if not kept: continue
            errors=[]
            for m in (model,SPB):
                pred=data[m]
                metrics.append(dict(sample=name,model=m,**stats(kept,ref,pred,key)))
                errors.append([abs(pred[c][key]-ref[c][key]) for c in kept])
                if name in ('common','raw_clean'):
                    for g in sorted({props[c]['family'] for c in kept}):
                        group=[c for c in kept if props[c]['family']==g]
                        families.append(dict(sample=name,family=g,model=m,**stats(group,ref,pred,key)))
                if key in ('work',*COSTS):
                    for k in (1,3,5,10):
                        decisions.append(dict(sample=name,n=len(kept),model=m,**selection(kept,ref,pred,key,k)))
            ue,se=np.array(errors)
            deltas.append(dict(sample=name,model=model,metric=key,unified_mae=ue.mean(),spb_mae=se.mean(),
                 reduction_pct=100*(1-ue.mean()/se.mean()) if se.mean()>0 else None,
                 **paired(kept,props,ue-se)))
        for m in (model,SPB):
            for rule in ('both','purity'):
                labels.append(dict(sample=name,model=m,**confusion(ids,ref,data[m],rule)))
        a,b=[np.array([int(classify(pred[c])!=classify(ref[c])) for c in ids]) for pred in (u,s)]
        deltas.append(dict(sample=name,model=model,metric='misclassification_pp',
                           unified_mae=100*a.mean(),spb_mae=100*b.mean(),reduction_pct=None,
                           **paired(ids,props,100*(a-b))))
    for key in ('work',*COSTS):
        truth=[c for c in props if ref[c]['valid'] and key in ref[c]]
        for m in (model,SPB):
            for k in (1,3,5,10):
                decisions.append(dict(sample='oracle_available',n=len(truth),model=m,
                                      **selection(truth,ref,data[m],key,k)))
    for name,rows in [('metrics',metrics),('classification',labels),('ranking',decisions),
                      ('paired',deltas),('families',families)]:
        table(name,rows,dest)
    print(dest, {k:len(ids) for k,ids in samples.items()})
    return samples

def compare_heat(props,data,model,samples,dest):
    # Estimate changes caused by replacing only the two heats, on fixed IDs.
    first={m:{r['id']:r for r in read(ROOT/'uptake'/model/'process.csv') if r['model']==m}
           for m in (model,SPB)}
    ref=data['oracle']
    rows=[]
    for sample in ('common','raw_clean','known_heat','clean_known_heat'):
        use=[c for c in samples[sample] if all(d[c]['valid']=='True' for d in first.values())]
        if not use: continue
        for m in (model,SPB):
            for k in (*METRICS,'misclassification_pp'):
                if k=='misclassification_pp':
                    ids=use
                    before=[100*int((first[m][c]['pass_95_90']=='True')!=classify(ref[c])) for c in ids]
                    after=[100*int(classify(data[m][c])!=classify(ref[c])) for c in ids]
                else:
                    ids=[c for c in use if all(k in d[c] for d in data.values()) and all(d[c][k] for d in first.values())]
                    if not ids: continue
                    before=[abs(float(first[m][c][k])-ref[c][k]) for c in ids]
                    after=[abs(data[m][c][k]-ref[c][k]) for c in ids]
                summary=paired(ids,props,np.array(after)-before)
                rows.append(dict(sample=sample,model=m,metric=k,uptake_only=np.mean(before),
                    predicted_heat=np.mean(after),**{k:v for k,v in summary.items() if 'lower_families' not in k}))
    table('heat_effect',rows,dest)

def audit(phase):
    props=prepare()
    assert props==json.loads((ROOT/'panel.json').read_bytes())
    print('verified exports and frozen baseline',phase)
    data,files=collect(phase,props)
    root=ROOT/phase
    for model in MODELS:
        dest=root/model
        dest.mkdir(exist_ok=True)
        matched={m:data[m] for m in ('oracle',model,SPB)}
        details(phase,props,matched,dest)
        samples=compare(props,matched,model,dest)
        if phase=='predicted_heat':
            compare_heat(props,matched,model,samples,dest)
        upstream=[r for r in read(UP/'metrics.csv') if r['model'] in (model,SPB)]
        table('upstream',upstream,dest)
        save(dest/'run_info.json',dict(phase=phase,model=model,unified_train=int(model.split('_')[1]),
            spb_train=4996,supervised_matched=model==MODELS[0],seed=1,
            reference='label-based EDSL and 40-cell VSA, N2 Qst fallback for 41 IDs',
            uptake_only=phase=='uptake',heat_points=HEATS,groups=12,scenario=[1,.08,.019],
            bootstrap=dict(block='family',draws=BOOT,seed=SEED),
            sample_counts={k:len(v) for k,v in samples.items()},
            upstream_manifest=UP_SHA,baseline_manifest=BASE_SHA,panel_sha256=sha(ROOT/'panel.json')))
        write_manifest(dest,[])
        files.extend(sorted(f for f in dest.iterdir() if f.is_file()))
    valid=[r for rows in data.values() for r in rows.values() if r['valid']]
    save(root/'checks.json',dict(phase=phase,valid=len(valid),checked=sum(map(len,data.values())),
        solver='Skarstrom 0.26.1',maxima_valid={k:max(r[k] for r in valid) for k in ('external','internal','mb','eb','delta')},
        upload=UP_SHA,baseline=BASE_SHA))
    write_manifest(root,files)
    print('verified phase',phase,len(files))

def shortlists(phase,model):
    """List label-verified outcomes of each proposed candidate for threshold diagnosis."""
    dest=ROOT/phase/model
    data={(r['model'],r['id']):r for r in read(dest/'process.csv')}
    out=[]
    for r in read(dest/'ranking.csv'):
        if r['sample'] not in ('common','raw_clean') or r['k']!='3': continue
        m,key=r['model'],r['metric']
        proposed=r['proposed'].split('|') if r['proposed'] else []
        for rank,c in enumerate(proposed,1):
            a,b=data[m,c],data['oracle',c]
            out.append(dict(sample=r['sample'],model=m,metric=key,rank=rank,id=c,
                forecast=float(a[key]),reference=float(b[key]),oracle_best=r['oracle_best'],
                oracle_min=r['oracle_min'],forecast_purity=a['purity'],forecast_recovery=a['recovery'],
                reference_purity=b['purity'],reference_recovery=b['recovery'],
                purity_gap_pp=float(b['purity'])-95,recovery_gap_pp=float(b['recovery'])-90,
                verified_pass=b['pass_95_90']))
    table(f'shortlists_{phase}_{model}',out,ROOT)

def close():
    paths=[]
    for phase in PHASES:
        for model in MODELS: shortlists(phase,model)
        manifest=ROOT/phase/'SHA256SUMS'
        paths.extend([manifest,*(manifest.parent/line.split()[1] for line in manifest.read_text().splitlines())])
    base=Path(__file__).resolve().parents[1]
    files=['src/unified_metrics.py','src/unified_replay.py','tests/test_unified.py','tests/test_unified_output.py']
    save(ROOT/'provenance.json',dict(code={f:sha(base/f) for f in files},baseline=str(OLD),
          baseline_sha256=BASE_SHA,inputs=str(UP),input_sha256=UP_SHA,
          workflow='uptake reuses both archived baselines, predicted_heat reuses oracle only',
          pretraining='SpbNet externally pretrained, corpus membership unknown. Unified initialized from scratch.'))
    write_manifest(ROOT,paths)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('phase',choices=(*PHASES,'close'))
    phase=ap.parse_args().phase
    if phase=='close': close()
    else: audit(phase)
