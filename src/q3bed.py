"""CPU-only dry binary LPP validation. Skarstrom 0.26.1 packaged literature decks.
External work integral Nguyen 139550 eq.8, not a measured equipment power.
"""
import os, csv, json, math, hashlib, multiprocessing as mp
from pathlib import Path
import numpy as np
from inventory import write,sha
from q3data import Q
B=Q/'bed'
CASES=['Nguyen2023_Exp_'+x for x in ('VI','VII','VIII','IX','X')]+['Perez2019_'+x for x in ('D1','E','F')]
def work(pressure,flow,temp,time,feed=False):
    p,n,T,t=[np.asarray(x,dtype=float) for x in (pressure,flow,temp,time)]
    if min(p)<=0 or min(T)<=0 or min(np.diff(t))<0 or not np.isfinite(p+n+T+t).all():raise ValueError('boundary')
    ratio=np.maximum(1,p/1e5 if feed else 1e5/p)
    power=np.maximum(n,0)*8.314462618*T*(1.4/.4)/.72*(ratio**(.4/1.4)-1)
    return float(np.trapezoid(power,t))
def reference(case):
    calf=case.startswith('Nguyen')
    path=Q/'cache/sk/core/test/papers'/('nguyen_2023' if calf else 'perez_2019')/'reference_values.csv'
    with path.open() as f:
        return {r['quantity']:float(r['value']) for r in csv.DictReader(f) if r['case']==('Experiment' if calf else 'Config')+case.split('_')[-1]}
def run(case,deck=None,dest=B):
    import skarstrom as sk
    assert sk.__version__=='0.26.1' and os.environ['CUDA_VISIBLE_DEVICES']==''
    path=deck or Path(sk.__file__).parent/'data/decks'/(case+'.json')
    sim=sk.Simulation(str(path))
    r=sim.run()
    print(case,r.status,r.css_reached,r.cycles_run,r.healthy,flush=True)
    if not r.ok:raise RuntimeError(r.message)
    k=next(x for x in sim.kpis(cycle=-1) if x.component=='CarbonDioxide')
    js={};energy={};evac=0
    for stream in sim.streams():
        i,name=stream['step'],stream['name']
        if i not in (2,3) and 'inlet' not in name.lower():continue
        def series(v,c=None):return sim.stream_series(i,name,v,c)
        flow=series('molar_flow_rate');p=series('pressure');T=series('temperature')
        n=np.array(flow.values)*(-1 if i==3 else 1)
        t=flow.time
        assert np.array_equal(t,p.time) and np.array_equal(t,T.time)
        energy[name]=work(p.values,n,T.values,t,i<2)
        if i==3:evac=float(np.trapezoid(n*series('mole_fraction','CarbonDioxide').values,t))
        js[name]=dict(duration_s=float(t[-1]),Pmin_Pa=float(min(p.values)),Pmax_Pa=float(max(p.values)),Tmin_K=float(min(T.values)),Tmax_K=float(max(T.values)),J=energy[name])
    assert len(js)==4 and evac>0
    spec=sum(energy.values())/(evac*.04401*3600)
    ref=reference(case)
    p=100*k.purity; rec=100*k.recovery
    balance=max(abs(x.mass_balance_error) for x in sim.kpis(cycle=-1))
    dpu=p-ref['CO2_purity_model'];dre=rec-ref['CO2_recovery_model']
    de=spec/ref['energy_model']-1 if 'energy_model' in ref else None
    physics=bool(r.css_reached and r.healthy and k.valid and balance<.01 and abs(k.energy_balance_error)<.01 and 0<p<=100 and 0<rec<=100 and math.isfinite(spec) and spec>0)
    out=dict(case=case,material='CALF-20' if case.startswith('Nguyen') else '13X',cycles=r.cycles_run,css=r.css_reached,healthy=r.healthy,physics=physics,
        mass_err_max=balance,energy_err=k.energy_balance_error,purity_pct=p,recovery_pct=rec,
        model_purity_pct=ref['CO2_purity_model'],model_recovery_pct=ref['CO2_recovery_model'],exp_purity_pct=ref['CO2_purity_exp'],exp_recovery_pct=ref['CO2_recovery_exp'],
        delta_purity_pp=dpu,delta_recovery_pp=dre,work_kWh_t=spec,model_work_kWh_t=ref.get('energy_model'),work_relative_error=de,
        reproduction_3pp=physics and max(abs(dpu),abs(dre))<=3,design_95_90=physics and p>=95 and rec>=90,
        deck_sha256=sha(path.read_bytes()))
    write(dest/(case+'.json'),dict(result=out,streams=js,ref=ref,evac_mol=evac,solver=sk.__version__))
    print(case,out,flush=True)
    return out
def summary(rows):
    with (B/'calibration.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    write(B/'gate.json',dict(status='BLOCKED',screening=False,rows=len(rows),passed_physics=sum(x['physics'] for x in rows),
          reproduction_3pp=sum(x['reproduction_3pp'] for x in rows),design_95_90=sum(x['design_95_90'] for x in rows),
          reason='No calibrated plant cost basis or independent 13X LPP energy reference for these lab operating points. No MOF screening.',
          work='Nguyen eq.8 equivalent molar flow, gamma=1.4 eta=0.72, 1bar discharge; include adsorption pressure drop; no LPP compression. Same engineering assumptions applied to 13X.'))
if __name__=='__main__':
    B.mkdir(exist_ok=True)
    with mp.get_context('fork').Pool(4) as pool:summary(pool.map(run,CASES))
