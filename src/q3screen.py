"""40-cell non-isothermal LPP simulations. All pressures in Pa internally."""
import os,math,json,sys,subprocess,time
import numpy as np
from pathlib import Path
from q3panel import W,AUTH,Q,sha,write,CO2,CH4
from q3bed import work
from harness import emit
from concurrent.futures import ProcessPoolExecutor,as_completed
R=8.314462618
B=Q/'bed'
def setv(obj,v):
    obj.update(Value=float(v),Expression=str(float(v)))
def val(d,k):return d[k]['Value']
def ptr(x):return x['ptr_wrapper']['data']
def walk(obj,fn):
    if isinstance(obj,dict):
        fn(obj)
        for v in obj.values():walk(v,fn)
    if isinstance(obj,list):
        for v in obj:walk(v,fn)
def panel():
    info=json.loads((W/'authorization.json').read_bytes());b=(W/'panel.json').read_bytes()
    assert info['approval']==AUTH and info['sha']==sha(b)
    return json.loads(b)
def template(ref):
    return B/'mesh'/('5000_2000/40/Perez2019_D1.input.json' if ref=='13X' else '4600_2400/40/Nguyen2023_Exp_VII.input.json')
def make(cid,row,y,ph,pi,pl,T=298.):
    assert 0<pl<pi<ph
    methane=row and row['task']=='cbm'
    gas='Methane' if methane else 'CarbonDioxide'
    payload=template(cid).read_text().replace('CarbonDioxide',gas)
    d=json.loads(payload)['value0']
    bed=d['Bed'];layer=bed['Layers']['Layers'][0]
    ads=d['Adsorbent_Directory']['Adsorbents'][0]['value'];source=ads['Adsorption_Source']
    if row:
        assert row['id']==cid
        ads['Name']=layer['Name']=cid
        setv(ads['Density'],row['rho']*.65)
        # EDSL concentration convention b0*exp(U/RT)*c; convert bar^-1 at Tref.
        a,b1,b2=row['sites']
        qs=ptr(source['Isotherms'][0]['value'])['Isotherm_Params']
        for idx,(b,H) in enumerate(zip([b1,b2],row['heat'])):
            assert qs[idx]['key']==[gas,'Nitrogen'][idx]
            setv(source['Heat_Of_Adsorption'][idx]['value'],H*1000)
            U=H*1000-R*298.
            for j in range(2):
                prm=qs[idx]['value']
                setv(prm[f'IP_m{j+1}'],a[j])
                setv(prm[f'IP_b{j+1}'],b[j]*R*298/1e5*math.exp(-U/(R*298)))
                setv(prm[f'IP_q{j+1}'],U)
        if methane:
            for k in ['Gas_Heat_Capacity','Adsorbed_Heat_Capacity']:
                for v in d['Fluid'][k]:
                    if v['key']==gas:setv(v['value'],35.7)
    init=d['Initial_Conditions'];setv(init['Initial_Pressure'],ph)
    def settings(x):
        for k in ('Ambient_Temperature','Boundary_Temperature','Initial_Temperature','Initial_Wall_Temperature','Inlet_Temperature'):
            if k in x:setv(x[k],T)
        for k in ['Boundary_Mole_Fraction','Initial_Composition']:
            if k in x and len(x[k])==2 and 0<val(x[k][0],'value')<1:
                for rec in x[k]:setv(rec['value'],y if rec['key']==gas else 1-y)
        if 'Cycle_Endpoint_Summary' in x:x['Cycle_Endpoint_Summary']['Is_Valid']=False
    walk(d,settings)
    steps=d['Cycle']['Step_List'];d['Cycle']['Number_Of_Cycles']=1200
    for i in [0,1]:
        top=ptr(steps[i]['Top_Boundary_Condition'])['Boundary_Stream_List']
        ambient=ptr(top[0])
        setv(ptr(ambient['Boundary_Value'])['Constant_Value'],ph)
        stream=ptr(ptr(steps[i]['Bottom_Boundary_Condition'])['Boundary_Stream_List'][0])
        z=ptr(ptr(stream['Boundary_Flow'])['Profile'])['Constant_Value']
        if cid!='13X':setv(z,z['Value']*(ph/1e5)*(293/T))
    for i,side,end in [(2,'Top',pi),(3,'Bottom',pl),(4,'Top',ph)]:
        pressure=ptr(ptr(steps[i][side+'_Boundary_Condition'])['Boundary_Pressure'])
        setv(pressure['End_Value'],end)
        if i==4:setv(pressure['Start_Value'],pl)
    assert layer['Domain']['Number_Of_Cells']==40
    return {'value0':d}
def solve(params,cycles=None,*,limit=1200):
    import skarstrom as sk
    assert sk.__version__=='0.26.1' and os.environ['CUDA_VISIBLE_DEVICES']==''
    cid,row,y,ph,pi,pl,label=params
    cbm=bool(row and row['task']=='cbm')
    gas='Methane' if cbm else 'CarbonDioxide'
    deck=make(cid,row,y,ph,pi,pl)
    deck['value0']['Cycle']['Number_Of_Cycles']=limit
    d=deck['value0'];layer=d['Bed']['Layers']['Layers'][0]
    area=np.pi/4*val(d['Bed']['Shape']['data'],'Diameter')**2
    volume=val(layer['Domain'],'Length')*area
    kg=volume*(1-val(layer,'Bed_Void_Fraction'))*val(d['Adsorbent_Directory']['Adsorbents'][0]['value'],'Density')
    dt=sum(val(step,'Step_Time') for step in d['Cycle']['Step_List'])
    folder=W/label;folder.mkdir(exist_ok=True,parents=True)
    path=folder/(cid+'.input.json')
    path.write_text(json.dumps(deck,allow_nan=False))
    sim=sk.Simulation(str(path));r=sim.run(cycles=cycles)
    if not r.ok:raise RuntimeError(r.message)
    k=next(x for x in sim.kpis(cycle=-1) if x.component==gas)
    power=0.;moles=0.;feed=0.;bulk=0.;streams={}
    for s in sim.streams():
        i,name=s['step'],s['name']
        if i not in [2,3] and 'inlet' not in name.lower():continue
        def series(key,c=None):return sim.stream_series(i,name,key,c)
        f=series('molar_flow_rate');n=f.values*(-1 if i==3 else 1);t=f.time
        p=series('pressure').values;T=series('temperature').values
        component=series('mole_fraction',gas).values
        m=float(np.trapezoid(n*component,t));total=float(np.trapezoid(n,t))
        if cbm:
            # Charge all external feed from 1 to 10 bar. No vacuum, no expansion credit.
            gamma=1.35
            J=total*R*298*gamma/(gamma-1)*((ph/1e5)**((gamma-1)/gamma)-1)/.72 if i<2 else 0.
        else:J=work(p,n,T,t,i<2)
        power+=J
        streams[name]=dict(J=J,mol=m,bulk=total,t_s=float(t[-1]),Pmin=float(min(p)),Pmax=float(max(p)),Tmin=float(min(T)),Tmax=float(max(T)))
        if i==3:moles=m;bulk=total
        if i<2:feed+=m
    assert len(streams)==4 and np.isclose(sum(v['t_s'] for v in streams.values())+val(d['Cycle']['Step_List'][4],'Step_Time'),dt)
    if min(moles,bulk,feed)<=0:raise ValueError('nonpositive product or feed')
    purity=100*k.purity;recovery=100*k.recovery
    balance=max(abs(x.mass_balance_error) for x in sim.kpis(cycle=-1))
    delta=max(abs(purity-100*moles/bulk),abs(recovery-100*moles/feed))
    valid=bool(r.css_reached and r.healthy and k.valid and balance<.01 and abs(k.energy_balance_error)<.01 and 0<purity<=100.00001 and 0<recovery<=100.00001 and delta<1 and power>0)
    molar_mass=.016043 if cbm else .04401
    nm3=moles*R*273.15/101325
    specific=power/3.6e6/(nm3 if cbm else moles*molar_mass/1000)
    rowout=dict(id=cid,basis=label,component=gas,y=y,P_high_bar=ph/1e5,P_int_bar=pi/1e5,P_low_bar=pl/1e5,T_K=298,cells=40,cycles=r.cycles_run,css=r.css_reached,healthy=r.healthy,valid=valid,meets_target=valid and (purity>=90 if cbm else purity>=95 and recovery>=90),purity_pct=purity,recovery_pct=recovery,
        kWh_t_CO2=None if cbm else specific,kWh_Nm3_CH4=specific if cbm else None,
        productivity_t_m3_d=moles*molar_mass/1000*86400/dt/volume,productivity_mol_kg_h=moles*3600/dt/kg,
        feed_target_mol=feed,evac_target_mol=moles,evac_total_mol=bulk,cycle_s=dt,bed_m3=volume,bed_kg=kg,mass_err=balance,energy_err=k.energy_balance_error,quadrature_diff_pp=delta,
        power_J=power,deck_sha=sha(path.read_bytes()))
    for price in [4,6,8,10,12]:rowout[f'power_USD_per_{"Nm3" if cbm else "t"}_{price}ct']=specific*price/100
    write(folder/(cid+'.json'),dict(result=rowout,streams=streams))
    return rowout
def single(args):
    return solve(args,None)
def jobs(p):
    for c in ['CALF-20','13X']+CO2+CH4+sorted(p.keys()-set(CO2+CH4)):
        row=p.get(c)
        if row and row['task']=='cbm':yield (c,row,.5,1e6,2e5,1e5,'cbm')
        else:yield (c,row,.15,1e5,8000,5000,'coal')
def output(results,tag):
    names=sorted({key for r in results for key in r})
    fixed=[{k:r.get(k) for k in names} for r in sorted(results,key=lambda r:(r['basis'],r['id']))]
    emit(W/(tag+'.tmp'),fixed)
    (W/(tag+'.tmp')).replace(W/(tag+'.csv'))
def runmany(tasks,workers,tag):
    results=[];errors=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        mapping={pool.submit(single,a):a for a in tasks}
        for future in as_completed(mapping):
            a=mapping[future];c=a[0]
            try:
                row=future.result();results.append(row)
                print(tag,len(results),row['basis'],c,row['cycles'],row['valid'],row['purity_pct'],row['recovery_pct'])
            except Exception as e:
                print('ERROR',c,repr(e));errors.append([c,a[-1],repr(e)])
            write(W/(tag+'_status.json'),dict(completed=len(results),expected=len(tasks),errors=errors))
    if results:output(results,tag)
    if errors:raise RuntimeError(errors)
if __name__=='__main__':
    p=panel();tasks=list(jobs(p))
    if sys.argv[1]=='probe':
        for j in (0,1,2,7):
            a=tasks[j];print(solve((*a[:-1],'probe'),2))
    else:runmany(tasks,int(sys.argv[1]),'baseline')
