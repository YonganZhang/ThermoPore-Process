"""Post-solve accounting only. No new designs, thresholds or simulation retries."""
import cbm_metrics as gas
import coal_metrics as coal
from blind_replay import ROOT,MODELS,cases,sha,save,table
from blind_integrity import load
from unified_metrics import paired,thermal_control

def audit():
    props=load(ROOT/'panel.json')
    data={}; controls={}; detail=[]
    for phase,c,m,p in cases(props):
        path=ROOT/phase/'runs'/m/(c+'.json')
        deck=path.with_suffix('.deck')
        r=load(path)
        assert r['id']==c and r['model']==m and r['q']==p[m]['q'] and r['sha']==sha(deck)
        if phase=='cbm':
            ctrl=gas.validate_deck(deck,r,p)
            gas.verify_ledger(r)
            heat=[18,12]
            r['pass_target']=gas.classify(r,'double90')
        else:
            ctrl=thermal_control(coal.verify_deck(deck,c,p,r),p)
            coal.verify_fit(r)
            coal.ledger_check(r)
            coal.decorate(r)
            heat=p['heat']
            r['pass_target']=coal.classify(r)
            if phase=='predicted_heat':
                assert r['sites']==data['uptake'][m][c]['sites']
        assert controls.setdefault(c,ctrl)==ctrl
        data.setdefault(phase,{}).setdefault(m,{})[c]=r
        detail.append(dict(phase=phase,id=c,model=m,family=p['family'],reference_fallback=p.get('fallback',False),
              heat_1=heat[0],heat_2=heat[1],fit_converged=r['fit']['converged'],
              **{k:r.get(k) for k in ('status','valid','tea_valid','fit_rmse','pass_target',*coal.METRICS,
                       'cycles','external','internal','mb','eb','delta','sha')}))
    data['predicted_heat']['oracle']=data['uptake']['oracle']
    assert len(detail)==131
    table('process',detail,ROOT)
    metrics=[]; decisions=[]; classification=[]; differences=[]; summary=[]
    for phase,by_model in data.items():
        cbm=phase=='cbm'
        source=props['core' if cbm else 'hmof']
        ref=by_model['oracle']
        common=sorted(c for c in source if all(a[c]['valid'] for a in by_model.values()))
        samples={'common':common}
        samples['strict_fit']=[c for c in common if all(d[c]['fit']['converged'] and d[c]['fit_rmse']<=.1 for d in by_model.values())]
        if not cbm: samples['known_heat']=[c for c in common if not source[c]['fallback']]
        for m,d in by_model.items():
            summary.append(dict(phase=phase,model=m,n=len(d),valid=sum(r['valid'] for r in d.values()),
                hits=sum(r['valid'] and r['pass_target'] for r in d.values()),
                budget_exhausted=sum(not r['fit']['converged'] for r in d.values()),
                rmse_gt10pct=sum(r['fit_rmse']>.10 for r in d.values())))
            if m=='oracle': continue
            for sample,ids in samples.items():
                meta=dict(phase=phase,model=m,sample=sample,groups=len({source[c]['family'] for c in ids}))
                for key in (gas.METRICS if cbm else coal.METRICS):
                    eligible=[c for c in ids if all(key in rows[c] for rows in by_model.values())]
                    if not eligible: continue
                    row=coal.stats(eligible,ref,d,key)
                    if cbm and key=='work': row['units']='kWh/Nm3 CH4'
                    metrics.append({**meta,**row})
                    if m!='spb_multi':
                        delta=[abs(d[c][key]-ref[c][key])-abs(by_model['spb_multi'][c][key]-ref[c][key]) for c in eligible]
                        contrast=paired(eligible,source,delta)
                        contrast['candidate_lower_families']=contrast.pop('unified_lower_families')
                        differences.append(dict(**meta,metric=key,**contrast))
                for rule in (gas.TARGETS if cbm else ('both','purity')):
                    result=gas.classification(ids,ref,d,rule) if cbm else coal.confusion(ids,ref,d,rule)
                    classification.append({**meta,**result})
                for k in (1,3):
                    if cbm:
                        for rule in gas.TARGETS:
                            result=gas.selection(ids,ref,d,rule,k)
                            decisions.append(dict(**meta,k=k,metric='work',rule=rule,oracle_hits=result['oracle_available'],
                                oracle_top=result['oracle_top'],proposed=result['predicted'],verified=result['realized_pick'],
                                feasible_n=result['feasible_proposed'],regret=result['regret'],outcome=result['outcome']))
                    else:
                        for key in ('work',*coal.COSTS):
                            use=[c for c in ids if all(key in rows[c] for rows in by_model.values())]
                            result=coal.selection(use,ref,d,key,k)
                            decisions.append(dict(**meta,k=k,metric=key,rule='95_90',oracle_hits=result['oracle_hits'],
                                oracle_top=result['oracle_best'],proposed=result['proposed'],verified=result['best_verified'],
                                feasible_n=result['feasible_n'],regret=result['regret'],outcome=result['status']))
    for name,rows in [('process_metrics',metrics),('process_paired',differences),('classification',classification),
                     ('ranking',decisions),('quality',summary)]: table(name,rows,ROOT)
    valid=[r for r in detail if r['valid']]
    result=dict(n=len(detail),valid=len(valid),max_residuals={k:max(r[k] for r in valid) for k in ('mb','eb','internal','external','delta')},
        solver='Skarstrom 0.26.1',mesh=40,feed_temperature_K=298,
        uptake='4B at 1/0.08/0.019 bar, original N2 Qst fallback 12.2014 kJ/mol where absent',
        predicted_heat='Separate 4B with model CO2 Qst at 0.1 bar and N2 Qst at 0.9 bar, reuses label oracle',
        cbm='4A at 10/1.9/0.1 bar, 18/12 kJ/mol, CH4 work per normal cubic metre',
        uncertainty='Exploratory family resampling only. No tuning. Label-based simulation reference, no measured process data.')
    save(ROOT/'process_check.json',result)
    print(result)

if __name__=='__main__': audit()
