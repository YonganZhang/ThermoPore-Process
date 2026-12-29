"""Recompute saved endpoints without importing the upstream analysis."""
import csv, json, math
import numpy as np
from process_bed import A,Q,O,S,R,REF,PANEL,sha,read,verify,save,val

def close(a,b):
    assert math.isclose(float(a),float(b),abs_tol=2e-9,rel_tol=1e-8),(a,b)

def cost(work,productivity,rho,recovery,price,electricity=.08):
    # One-hour gross emissions of 480 t. Cash flows in 2022 USD.
    throughput=4.8*recovery
    annual=throughput*7997.88  # 8760 * 0.913
    volume=throughput*24/productivity
    kw=throughput*work
    vessels=2*math.ceil(volume/200)
    pumps=math.ceil(kw/2500)
    v=volume/vessels
    p=kw/pumps
    def purchased(x,c1,c2,c3):
        return 10**c1 * x**(c2+c3*math.log10(x))
    installed=(vessels*4.07*purchased(v,3.4974,.4485,.1074)+pumps*2.7*purchased(p,2.2897,1.3604,-.1027))*1.18*726.5/397
    annuity=sum(1.08**-yr for yr in range(1,26))
    cap=installed*sum(weight*1.08**yr for yr,weight in enumerate([0,.3,.3,.4]))/annuity
    maint=.025*installed
    fixed=maint+.02*installed+300000+.3*(300000+.4*maint)
    inventory=volume*rho*price*sum(1.08**(-5*i) for i in range(5))/annuity
    return dict(usd_t=(cap+fixed+inventory)/annual+work*electricity,power=work*electricity,
                inventory=inventory/annual,fixed=fixed/annual,capital=cap/annual,
                in_range=.3<=v<=520 and 450<=p<=3000)

def calibration():
    rows=read(Q/'bed/calibration.csv')
    assert len(rows)==8
    out={}
    for r in rows:
        name=r['case']
        doc=json.loads((Q/'bed'/(name+'.json')).read_bytes())
        assert doc['solver']=='0.26.1' and sha(Q/'cache/lib/skarstrom/data/decks'/(name+'.json'))==r['deck_sha256']
        group,key=('nguyen_2023','Experiment') if name.startswith('Nguyen') else ('perez_2019','Config')
        ref={x['quantity']:float(x['value']) for x in read(Q/'cache/sk/core/test/papers'/group/'reference_values.csv') if x['case']==key+name.split('_')[-1]}
        err=[]
        for metric in ['purity','recovery']:
            for t in ['model','exp']: close(r[f'{t}_{metric}_pct'],ref[f'CO2_{metric}_{t}'])
            err.append(float(r[metric+'_pct'])-ref['CO2_'+metric+'_model'])
        close(sum(x['J'] for x in doc['streams'].values())/doc['evac_mol']/.04401/3600,r['work_kWh_t'])
        assert (max(map(abs,err))<=3)==(r['reproduction_3pp']=='True')
        assert r['healthy']==r['css']==r['physics']=='True'
        assert max(abs(float(r[k])) for k in ['mass_err_max','energy_err'])<.01
        out[name]=err
    return dict(model_errors_pp=out,passed_3pp=sum(max(map(abs,z))<=3 for z in out.values()))

def baseline():
    rows=read(S/'baseline.csv')
    assert len(rows)==119 and {r['id'] for r in rows}==set(PANEL)|set(REF)
    nvalid=hits=0
    for r in rows:
        c=r['id']
        base=S/r['basis']
        p=base/(c+'.input.json')
        assert sha(p)==r['deck_sha']
        d=json.loads(p.read_bytes())['value0']
        streams=json.loads((base/(c+'.json')).read_bytes())['streams']
        layer=d['Bed']['Layers']['Layers'][0]
        V=math.pi*(val(d['Bed']['Shape']['data'],'Diameter')/2)**2*val(layer['Domain'],'Length')
        m=V*(1-val(layer,'Bed_Void_Fraction'))*val(d['Adsorbent_Directory']['Adsorbents'][0]['value'],'Density')
        dt=sum(val(x,'Step_Time') for x in d['Cycle']['Step_List'])
        assert layer['Domain']['Number_Of_Cells']==40 and val(d['Initial_Conditions'],'Initial_Temperature')==298
        for value,k in [(m,'bed_kg'),(V,'bed_m3'),(dt,'cycle_s')]: close(value,r[k])
        cbm=r['basis']=='cbm'
        target=next(x for k,x in streams.items() if k.startswith('Evacuation'))
        inlet=[x for k,x in streams.items() if 'inlet' in k.lower()]
        feed=sum(x['mol'] for x in inlet)
        n=target['mol']
        for value,k in [(feed,'feed_target_mol'),(n,'evac_target_mol'),(target['bulk'],'evac_total_mol')]: close(value,r[k])
        pu=100*n/target['bulk']
        rec=100*n/feed
        diff=max(abs(pu-float(r['purity_pct'])),abs(rec-float(r['recovery_pct'])))
        close(diff,r['quadrature_diff_pp'])
        J=sum(x['J'] for x in streams.values())
        if cbm: close(J,2*feed*R*298*(10**(.35/1.35)-1)*1.35/.35/.72)
        close(J,r['power_J'])
        specific=J/3.6e6/n/(R*273.15/101325 if cbm else .04401/1000)
        close(specific,r['kWh_Nm3_CH4' if cbm else 'kWh_t_CO2'])
        for ct in [4,6,8,10,12]: close(specific*ct/100,r[f'power_USD_per_{"Nm3" if cbm else "t"}_{ct}ct'])
        close(n*(.016043 if cbm else .04401)*86.4/V/dt,r['productivity_t_m3_d'])
        close(n/m*3600/dt,r['productivity_mol_kg_h'])
        if r['valid']=='True':
            assert r['css']==r['healthy']=='True' and max(abs(float(r[k])) for k in ('mass_err','energy_err'))<.01
            nvalid+=1
            hits+=int(pu>=90 if cbm else pu>=95 and rec>=90)
    return dict(n=len(rows),valid=nvalid,hits=hits,max_quadrature_pp=max(float(r['quadrature_diff_pp']) for r in rows))

def c3(allowed):
    tsd={r['id']:float(r['0']) for r in read(A/'tsd.csv')}
    inv={r['id']:r for r in read(S/'cracker/inversion.csv')}
    assert set(inv)<=allowed
    diffs=[]; rev=hot=hotrev=0
    for r in read(A/'c3h6c3h8coremof.csv'):
        c=r['id']
        q8,q6,s,si=[float(r[k]) for k in ('0','1','2','6')]
        if not (q8>0 and q6>0 and s>0): continue
        y=q8/(q8+q6*s)
        diffs.append(abs(y-.15))
        close(y,inv[c]['feed_y8_inferred'])
        flip=min(s,si)<1<max(s,si)
        assert flip==(inv[c]['reversal']=='True')
        rev+=flip
        if tsd.get(c,0)>=300: hot+=1;hotrev+=flip
    assert len(diffs)==1690 and rev==131 and hot==344 and hotrev==31 and max(diffs)<1e-6
    return dict(finite=len(diffs),reversals=rev,tsd300=hot,tsd300_reversals=hotrev,max_y_error=max(diffs))

def hydrogen(allowed):
    assert sha(A/'clean_hmof.json')=='85abea95e8af92b03d04adcd608d3bc6d4780d037fa98673610ebee33f9611b3'
    raw=json.loads((A/'clean_hmof.json').read_bytes())
    assert set(raw)<=allowed
    library=read(S/'hydrogen/library.csv')
    assert len(library)==len(raw)==134097 and {x['id'] for x in library}==set(raw)
    valid=[]; bins={}
    for r in library:
        a=raw[r['id']]
        h,l=a['H2_q_100'],a['H2_q_2']
        for x,k in [(h,'g_L_100bar'),(l,'g_L_2bar'),(h-l,'usable_g_L')]: close(x,r[k])
        assert (h>0 and h>=l>=0)==(r['valid']=='True')
        if h>0 and h>=l>=0:
            valid.append(r)
            if 'H2_heat_2' in a: bins.setdefault(math.floor(2*a['H2_heat_2'])/2,[]).append(h-l)
    assert len(valid)==131385
    winners=[]
    for metric,k in [('g_L_100bar','rank_100bar'),('usable_g_L','rank_delivery')]:
        ordered=sorted(valid,key=lambda r:-float(r[metric]))
        assert all(int(r[k])==i for i,r in enumerate(ordered,1))
        winners.append(ordered[0]['id'])
    for r in read(S/'hydrogen/qst_bins.csv'):
        b=bins[float(r['lower'])]
        close(len(b),r['n']);close(np.median(b),r['median_g_L'])
    from CoolProp.CoolProp import PropsSI
    hi,lo=[PropsSI('D','P',p,'T',77,'Hydrogen') for p in (1e7,2e5)]
    for r in read(S/'hydrogen/range_scenarios.csv'):
        a=raw[r['id']]; phi=float(r['crystal_fraction'])
        kg=.1*((a['H2_q_100']-a['H2_q_2'])*phi+(hi-lo)*(1-phi))
        close(kg,r['deliverable_kg']);close(100*kg/float(r['H2_kg_per_100km']),r['equivalent_km'])
    return dict(valid=len(valid),static=winners[0],delivery=winners[1],checked_scenarios=12)

def tea():
    p=S/'tea_sensitivity.csv'
    if not p.exists():return 'pending upstream output'
    lookup={}
    for file in ['baseline','extended','sensitivity','reference_designs','winners']:
        if not (S/(file+'.csv')).exists(): continue
        for r in read(S/(file+'.csv')):lookup[r['basis'],r['id']]=r
    counts={10:0,30:0,50:0}
    for s in read(p):
        price=int(float(s['sorbent_USD_kg']))
        if price not in counts:continue
        key=(s['basis'],s['id'])
        if key not in lookup:
            lookup[key]=json.loads((S/key[0]/(key[1]+'.json')).read_bytes())['result']
        r=lookup[key]
        t=cost(float(r['kWh_t_CO2']),float(r['productivity_t_m3_d']),float(r['bed_kg'])/float(r['bed_m3']),float(r['recovery_pct']),price,float(s['power_USD_kWh']))
        close(t['usd_t'],s['total_USD_t'])
        counts[price]+=1
    assert min(counts.values())>0
    return counts

def compare_formula():
    """Load the two pure upstream cost functions without importing its I/O globals."""
    import ast
    source=Q.parents[1]/'src/q3tea.py'
    tree=ast.parse(source.read_text())
    ns={'math':math,'LABEL':'parametric literature estimate'}
    tree.body=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in ('capital','economic')]
    exec(compile(tree,str(source),'exec'),ns)
    counts={10:0,30:0,50:0}
    largest=0
    files=['baseline','sensitivity','extended']
    if (S/'winners.csv').exists(): files.append('winners')
    expected=329+(json.loads((S/'winner_policy.json').read_bytes())['n'] if 'winners' in files else 0)
    rows=[r for file in files for r in read(S/(file+'.csv'))]
    if (S/'all_beds.csv').exists(): rows=read(S/'all_beds.csv')
    assert len(rows)==len({(r['basis'],r['id']) for r in rows})==expected
    checked=[]
    for row in rows:
        assert row['id'] in PANEL or row['id'] in REF
        assert sha(S/row['basis']/(row['id']+'.input.json'))==row['deck_sha']
        if row['component']!='CarbonDioxide' or row['valid']!='True': continue
        r={**row,**{k:float(row[k]) for k in ['kWh_t_CO2','productivity_t_m3_d','bed_kg','bed_m3','recovery_pct']}}
        for price in counts:
            a=ns['economic'](r,price)
            b=cost(r['kWh_t_CO2'],r['productivity_t_m3_d'],r['bed_kg']/r['bed_m3'],r['recovery_pct'],price)
            for k,j in [('inventory','inventory_USD_t'),('fixed','fixed_USD_t'),('capital','annualized_capital_USD_t')]:
                close(b[k],a[j])
            largest=max(largest,abs(b['usd_t']-(a['nonpower_USD_t']+.08*a['kWh_t'])))
            counts[price]+=1
            checked.append(dict(id=row['id'],basis=row['basis'],meets_target=row['meets_target'],usd_kg=price,**b))
    with (O/'tea_independent.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=checked[0].keys())
        writer.writeheader()
        writer.writerows(checked)
    out=dict(cases_checked=len(rows),test_rows=counts,max_difference_usd_t=largest,source_sha=sha(source),table=tea())
    save(O/'tea_check.json',out)
    return out

if __name__=='__main__':
    allowed=verify()
    out=dict(lock=sha(A/'locked_blind_families.json'),sealed_ids=277,sealed_groups=236,overlap=0)
    for k,f in [('calibration',calibration),('baseline',baseline),('c3',lambda:c3(allowed)),('hydrogen',lambda:hydrogen(allowed)),('tea',compare_formula)]:
        out[k]=f();print(k,out[k]);save(O/'audit.json',out)
