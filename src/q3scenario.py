"""Independent feed-equilibrium and scenario checks. Fixed-bed decks always use EDSL."""
import json,math,csv,collections
from statistics import median
import numpy as np
from q3screen import W,Q,panel,write,emit,sha
from q3process import iast
from harness import read
def equilibrium_audit():
    p=panel();rows=[]
    for c,v in p.items():
        coal=v['task']=='coal'
        a=np.array(v['sites'][0]);b=np.array(v['sites'][1:])
        y=np.array([.15,.85] if coal else [.5,.5]);P=1 if coal else 10
        z=b*y[:,None]*P
        e=np.sum(a*z/(1+z.sum(0)),1)
        q=iast(np.stack([a,a]),b,y,P)
        assert np.all(np.isfinite(e+q)) and np.all(e>0) and np.all(q>0)
        rows.append(dict(id=c,task=v['task'],y1=y[0],P_bar=P,EDSL_1=e[0],EDSL_2=e[1],IAST_1=q[0],IAST_2=q[1],
            rel_gap1=q[0]/e[0]-1,rel_gap2=q[1]/e[1]-1,fit_relative_rmse=v['relative_rmse'],
            heat1_imputed=not (v['raw_heat'][0] and v['raw_heat'][0]>0),heat2_imputed=not (v['raw_heat'][1] and v['raw_heat'][1]>0)))
    emit(W/'feed_closure.csv',rows)
    groups={}
    for k in ('coal','cbm'):
        r=[x for x in rows if x['task']==k]
        groups[k]=dict(n=len(r),imputed1=sum(x['heat1_imputed'] for x in r),imputed2=sum(x['heat2_imputed'] for x in r),
            fit_relative_rmse_median=median(x['fit_relative_rmse'] for x in r),fit_relative_rmse_max=max(x['fit_relative_rmse'] for x in r),
            abs_IAST_EDSL_feed_relative_gap_median=[median(abs(x['rel_gap'+j]) for x in r) for j in ['1','2']])
    pop=json.loads((Q/'cohort.json').read_bytes())
    groups['matched_support']={k:len(set(pop[k])&set(p)) for k in ('test','ch4n2')}
    groups['assumptions']=[
        'Skarstrom 0.26.1 40-cell transient non-isothermal solver. CALF-20 template for all MOFs, separate 13X template. Temperature 298 K. Template kinetics, heat capacity and voidage are scenarios. Pellet density 0.65 times CIF density.',
        'Primary equilibrium is common-capacity two-site extended Langmuir, q_i=sum a_j b_ij y_i P/(1+sum_i b_ij y_i P). b0=b(298)*R*298/1e5*exp(-U/(R*298)), U=1000*heat-R*298 (concentration convention). No kinetic measurements for screened MOFs.',
        'Fit CO2/N2 to 5+2 pure points and CH4/N2 to 3+3 values assuming equimolar mixtures. Least squares errors divided by max(0.02,q), N2 log-affinity difference penalty 0.002. IAST is feed sensitivity using the same fitted sites, not the bed closure or independent validation.',
        'CO2/N2 heats from 0.1/0.9 bar, missing or nonpositive replaced with nonblind median. CH4/N2 heats 18/12 kJ/mol assumed. PI,PL are pressure setpoints. See actual evacuation minima and balance residuals in boundary.csv.',
        'C3 50/50 scenario uses beta=.1,.3 of total loading from high-affinity sites at tabulated y8=.15. Kmix/q scale 5,25,100 when K unavailable, central 25 at 8x feed. Both heats assumed 30 kJ/mol. Light ambient outlet only, excludes internal LPP and blowdown. Reference cryogenic energy not on matching purity or utility basis.',
        'H2 library total g/L assumption. https://doi.org/10.1021/acs.jpcc.6b08729 . External gas density CoolProp 8.1.0. Illustrative 0.8/0.85 kg per 100 km, https://scene7.toyota.eu/is/content/toyotaeurope/toyota/nmsc/germany/broschueren-preislisten/preislisten/preisliste_mirai.pdf#page=15 .',
        'No transfer or model ranking from retrospective or unresolved materials. Only family-exclusive model predictions can enter matched comparisons.']
    write(W/'scenario_assumptions.json',groups)
    print(groups['coal'],groups['cbm'],groups['matched_support'])
def c3():
    folders=['cracker','cracker_flow8'];out=[];summary={}
    for i,folder in enumerate(folders):
        root=W/folder
        rows=read(root/'scenario.csv')
        assert len(rows)==[32,16][i] and len({r['sha256'] for r in rows})==len(rows)
        for r in rows:
            stem="{}_{}_{:.4f}_{}".format(r['id'],r['beta'],float(r['Kmix_per_q']),round(1e5*float(r['PL_bar'])))
            p=root/(stem+'.input.json')
            assert sha(p.read_bytes())==r['sha256']
            assert r['matched_saving_pct']==''
            r['flow_factor']=[1,8][i]
            r['duty_reference_GJ_t_low']=7.
            r['duty_reference_GJ_t_high']=13.5
            r['eligible_direct_comparison']=False
            if r['valid']=='True':
                assert float(r['light6_mol'])>0
                assert math.isclose(float(r['GJ_e_t_C3H6'])*1e6*float(r['light6_mol'])*.04208,float(r['J']))
            else:
                r['GJ_e_t_C3H6']=r['kWh_t_C3H6']=''
            out.append(r)
        valid=[r for r in rows if r['valid']=='True']
        def limits(k):
            z=[float(r[k]) for r in valid]
            return [min(z),max(z)] if z else []
        summary[folder]=dict(n=len(rows),valid_light_product=len(valid),css=sum(x['css']=='True' for x in rows),
            zero_light=sum(float(r['light6_mol'])==0 for r in rows),purity_pct=limits('light_C3H6_pct'),
            recovery_pct=limits('recovery_pct'),GJe_t=limits('GJ_e_t_C3H6'),matched_saving=None)
    emit(W/'cracker_scenarios.csv',out);write(W/'cracker_summary.json',summary)
    print(summary)
def bed():
    rows=[];groups=collections.defaultdict(list)
    from q3winners import cases
    for r in cases():
        a=json.loads((W/r['basis']/(r['id']+'.json')).read_bytes())
        t=a['result'];s=a['streams']
        assert all(str(v)==r[k] if v is not None else r[k]=='' for k,v in t.items())
        assert all(math.isclose(s[k]['mol']/s[k]['bulk'],t['y'],abs_tol=1e-6) for k in ['Feed 1 inlet','Feed 2 inlet'])
        bd=s['Blowdown Pressure Boundary Top'];ev=s['Evacuation Pressure Boundary Bottom']
        rows.append(dict(id=t['id'],basis=t['basis'],P_int_bar=t['P_int_bar'],P_low_bar=t['P_low_bar'],BD_min_bar=bd['Pmin']/1e5,
            evac_min_bar=ev['Pmin']/1e5,evac_max_bar=ev['Pmax']/1e5,valid=t['valid'],mass_err=t['mass_err'],energy_err=t['energy_err'],quadrature_diff_pp=t['quadrature_diff_pp']))
        key=(t['component'],t['y'],t['P_int_bar'],t['P_low_bar'])
        groups[key].append(t)
    assert len(rows)>=329
    emit(W/'boundary.csv',rows)
    summary=[]
    for k,a in sorted(groups.items()):
        valid=[x for x in a if x['valid']]
        ok=[x for x in valid if x['meets_target']]
        cost='kWh_t_CO2' if k[0]=='CarbonDioxide' else 'kWh_Nm3_CH4'
        best=min(ok,key=lambda x:x[cost]) if ok else None
        summary.append(dict(component=k[0],y=k[1],PI_bar=k[2],PL_bar=k[3],n=len(a),valid=len(valid),passes=len(ok),
            passes_excluding_references=sum(r['id'] not in ['13X','CALF-20'] for r in ok),max_purity_pct=max((r['purity_pct'] for r in valid),default=None),
            best_feasible_id=best['id'] if best else None,work_units=cost,min_work_feasible=best[cost] if best else None))
    emit(W/'conditions.csv',summary)
    print('bed',len(rows),sum(r['valid'] for r in rows),len(groups))
if __name__=='__main__':
    equilibrium_audit()
    c3()
    bed()
