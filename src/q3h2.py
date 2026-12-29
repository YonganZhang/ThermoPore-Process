"""77 K storage audit with retained-gas inventory and explicit packing assumptions."""
import os,sys,numpy as np,csv,math
from q3data import Q,write,labels
from harness import emit
sys.path.insert(0,str(Q/'cache/thermo'))
import CoolProp,CoolProp.CoolProp as CP
H=Q/'screen/hydrogen'
if __name__=='__main__':
    H.mkdir(parents=True,exist_ok=True)
    h=labels();ids=list(h);assert len(ids)==134097
    def get(k):return np.array([v.get(k,np.nan) for v in h.values()])
    hi=get('H2_q_100');lo=get('H2_q_2');work=hi-lo;heat=get('H2_heat_2')
    assert np.isfinite(hi+lo).all()
    ok=(hi>0)&(lo>=0)&(work>=0)
    def ranks(x):
        idx=np.argsort(-np.where(ok,x,-np.inf),kind='stable')
        return np.argsort(idx)+1
    st=ranks(hi);dyn=ranks(work)
    with (H/'library.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['id','g_L_100bar','g_L_2bar','usable_g_L','retained_fraction','Qst_2_kJ_mol','valid','rank_100bar','rank_delivery'])
        for j,c in enumerate(ids):
            w.writerow([c,hi[j],lo[j],work[j],lo[j]/hi[j] if hi[j]>0 else None,heat[j] if np.isfinite(heat[j]) else None,ok[j],st[j] if ok[j] else None,dyn[j] if ok[j] else None])
    rows=[]
    for start in np.arange(0,31,.5):
        use=ok&(heat>=start)&(heat<start+.5);v=work[use]
        if len(v):
            rows.append(dict(lower=start,upper=start+.5,n=len(v),median_g_L=float(np.median(v)),p90_g_L=float(np.quantile(v,.9)),mean_g_L=float(v.mean()),top_1pct=int((dyn[use]<=ok.sum()*.01).sum())))
    emit(H/'qst_bins.csv',rows)
    best=max((r for r in rows if r['n']>=200),key=lambda r:r['median_g_L'])
    ref=[CP.PropsSI('D','P',p*1e5,'T',77,'Hydrogen') for p in (100,2)]
    a=ids.index('hMOF-5027999');b=ids.index('hMOF-5030110')
    scenarios=[]
    for phi in [.5,.6,.7]:
        for consumption in [.8,.85]:
            for j in [a,b]:
                def cap(i):return (phi*work[i]+(1-phi)*(ref[0]-ref[1]))*.1
                delivery=cap(j)
                scenarios.append(dict(id=ids[j],volume_L=100,crystal_fraction=phi,H2_kg_per_100km=consumption,
                    deliverable_kg=delivery,remaining_kg=.1*(phi*lo[j]+(1-phi)*ref[1]),equivalent_km=100*delivery/consumption,
                    gain_km_vs_5030110=100*(delivery-cap(b))/consumption,gain_pct_vs_5030110=100*(delivery/cap(b)-1)))
    emit(H/'range_scenarios.csv',scenarios)
    summary=dict(n=len(h),valid=int(ok.sum()),missing_heat=int((~np.isfinite(heat)).sum()),eligible_heat_bins_n=int(sum(r['n'] for r in rows if r['n']>=200)),best_median_bin_n_ge_200=best,
        static_winner=ids[np.argmin(st)],delivery_winner=ids[np.argmin(dyn)],
        named=[dict(id=ids[i],high=hi[i],residual=lo[i],usable=work[i],fraction=lo[i]/hi[i],static_rank=int(st[i]),delivery_rank=int(dyn[i])) for i in [a,b]],
        fluid_density_kg_m3=ref,CoolProp=CoolProp.__version__,basis='Geometry-only 100 L scenario. Treat library g/L as total loading per crystal volume. Add free gas only outside crystals with CoolProp Hydrogen at 77 K. No cryocooler, insulation, boil-off, unusable external volume or weight penalty. Equivalent distance, not certified vehicle range. 0.5 kJ/mol bins of low-pressure Qst; no causal optimum.',
        sources=['https://doi.org/10.1021/acs.jpcc.6b08729','https://scene7.toyota.eu/is/content/toyotaeurope/toyota/nmsc/germany/broschueren-preislisten/preislisten/preisliste_mirai.pdf#page=15'])
    write(H/'summary.json',summary);print(summary)
