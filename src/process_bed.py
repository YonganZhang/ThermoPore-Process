"""Independent last-cycle external stream ledger for nonblind 298 K decks."""
import csv, json, math, os, hashlib, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

A,Q,O = [Path(os.environ[k]) for k in ('A','Q','O')]
S = Q/'screen'
R = 8.314462618
REF = ('13X','CALF-20')
def read(p):
    with p.open() as f: return list(csv.DictReader(f))
def save(p,obj):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(obj,allow_nan=False,sort_keys=True,indent=1))
    tmp.replace(p)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def put(x,v): x.update(Value=float(v),Expression=str(float(v)))
def ptr(x): return x['ptr_wrapper']['data']
def val(x,k): return x[k]['Value']
def verify():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    assert sha(A/'splits.csv')=='3b7152b3fdf3699bd926a161ff6d9cb312c8cd56cc4b03018cd2d0ac128c79f2'
    assert sha(A/'locked_blind_families.json')=='6bea143a46b11a12216409eacf12e8146da2738044cd7e6bd01d38d024c6ad9b'
    assert sha(S/'panel.json')=='54092110e5e9b41ff9246c511db02bd0289a04b3a7b1287ea43c7add2458bb60'
    meta=read(A/'splits.csv')
    sealed={r['group'] for r in meta if r['role']=='blind'}
    allowed={r['id'] for r in meta if r['role'] in ('dev','retrospective_public_only','unresolved_audit_only') and r['group'] not in sealed}
    assert len(sealed)==236 and sum(r['role']=='blind' for r in meta)==277 and set(PANEL)<=allowed
    assert all(float(r['TSD_C'])>=300 for r in read(S/'panel.csv') if r['task']=='cbm')
    return allowed
PANEL=json.loads((S/'panel.json').read_bytes())

def deck(cid,ads,bd,ev,pi,pl,cells,y=None,flow=1.,prediction=None):
    extra=cid not in REF and cid not in PANEL
    if extra:
        assert prediction and cid in json.loads((Q/'cohort.json').read_bytes())['test']
    task=PANEL.get(cid,{}).get('task','coal')
    path=S/task/(('CALF-20' if extra else cid)+'.input.json')
    doc=json.loads(path.read_bytes())
    d=doc['value0']
    high=val(d['Initial_Conditions'],'Initial_Pressure')
    assert 0<pl<pi<high and val(d['Initial_Conditions'],'Initial_Temperature')==298
    d['Bed']['Layers']['Layers'][0]['Domain']['Number_Of_Cells']=cells
    d['Solver_Settings']['Accelerate_Cyclic_Steady_State']['Method']=2
    steps=d['Cycle']['Step_List']
    donor=val(steps[0],'Step_Time')
    assert ads>donor and donor==val(steps[4],'Step_Time')
    for s,t in zip(steps,[donor,ads-donor,bd,ev,donor]): put(s['Step_Time'],t)
    for i,side,end,t in [(2,'Top',pi,bd),(3,'Bottom',pl,ev),(4,'Top',high,donor)]:
        profile=ptr(ptr(steps[i][side+'_Boundary_Condition'])['Boundary_Pressure'])
        put(profile['End_Value'],end)
        if 'Step_Time' in profile:
            put(profile['Step_Time'],t)
            if cid!='13X': put(profile['Factor'], math.exp((.153 if i==2 else .075)*t))
        if i==4: put(profile['Start_Value'],pl)
    for s in steps[:2]:
        inlet=ptr(ptr(s['Bottom_Boundary_Condition'])['Boundary_Stream_List'][0])
        z=ptr(ptr(inlet['Boundary_Flow'])['Profile'])['Constant_Value']
        put(z,z['Value']*flow)
        if y is not None:
            for x in inlet['value0']['Boundary_Mole_Fraction']:
                put(x['value'],1-y if x['key']=='Nitrogen' else y)
    if prediction is not None:
        adsorbent=d['Adsorbent_Directory']['Adsorbents'][0]['value']
        if extra:
            adsorbent['Name']=d['Bed']['Layers']['Layers'][0]['Name']=cid
            put(adsorbent['Density'],prediction['rho']*.65)
        src=adsorbent['Adsorption_Source']
        params=ptr(src['Isotherms'][0]['value'])['Isotherm_Params']
        a,*bs=prediction['sites']
        for i,(b,h) in enumerate(zip(bs,prediction['heat'])):
            put(src['Heat_Of_Adsorption'][i]['value'],h*1000)
            u=h*1000-R*298
            for j in (1,2):
                prm=params[i]['value']
                put(prm[f'IP_m{j}'],a[j-1])
                put(prm[f'IP_b{j}'],b[j-1]*R*298/1e5*math.exp(-u/(R*298)))
                put(prm[f'IP_q{j}'],u)
    return doc

def simulate(path):
    import skarstrom as sk
    assert sk.__version__=='0.26.1'
    d=json.loads(path.read_bytes())['value0']
    layer=d['Bed']['Layers']['Layers'][0]
    V=math.pi/4*val(d['Bed']['Shape']['data'],'Diameter')**2*val(layer['Domain'],'Length')
    rho=(1-val(layer,'Bed_Void_Fraction'))*val(d['Adsorbent_Directory']['Adsorbents'][0]['value'],'Density')
    dt=sum(val(s,'Step_Time') for s in d['Cycle']['Step_List'])
    sim=sk.Simulation(str(path))
    res=sim.run()
    if not res.ok: raise ValueError(res.message)
    ks=sim.kpis(cycle=-1)
    k=next(x for x in ks if x.component!='Nitrogen')
    gas=k.component
    cbm=gas=='Methane'
    gamma=1.35 if cbm else 1.4
    e=(gamma-1)/gamma
    ledger={}
    stats={}
    pair={}
    for st in sim.streams():
        i,n=st['step'],st['name']
        key=('feed' if 'inlet' in n.lower() else 'donor' if 'lpp' in n.lower() else 'vent') if i<2 else ['blow','evac','lpp'][i-2]
        f=sim.stream_series(i,n,'molar_flow_rate')
        t=f.time
        def series(field,c=None):
            x=sim.stream_series(i,n,field,c)
            assert np.array_equal(x.time,t)
            return x.values
        rate=f.values*(-1 if i>=3 else 1)
        y=series('mole_fraction',gas)
        p=series('pressure')
        T=series('temperature')
        assert min(p)>0 and min(T)>0
        stats[n]=[float(p.min()),float(p.max()),float(T.min()),float(T.max()),float(rate.min()),float(rate.max())]
        if key in ('donor','lpp'): pair[key]=(t,p,rate,T)
        flux=np.array([rate*y,rate*(1-y)])
        z=np.trapezoid(flux,t,axis=1)
        ratio=np.ones_like(p)
        if key=='feed': ratio=np.maximum(p/1e5,10 if cbm else 1)
        if key in ('evac','blow'): ratio=np.maximum(1e5/p,1)
        w=np.trapezoid(np.maximum(0,rate)*R*T*(ratio**e-1)/(.72*e),t)
        ledger[key]=ledger.get(key,np.zeros(3))+np.r_[z,w]
    feed,vent,blow,prod,donor,lpp=[ledger[x][:2] for x in ['feed','vent','blow','evac','donor','lpp']]
    pur=100*prod[0]/prod.sum()
    rec=100*prod[0]/feed[0]
    t,p,f,T=pair['donor']
    need=np.interp(t,*pair['lpp'][:2])
    boost=np.trapezoid(np.maximum(0,f)*R*T*(np.maximum(1,need/p)**e-1)/(.72*e),t)
    ledger['donor'][2]=boost
    work=sum(z[2] for z in ledger.values())
    ext=max(abs((feed-vent-blow-prod)/feed))
    internal=max(abs((donor-lpp)/feed))
    mb=max(abs(x.mass_balance_error) for x in ks)
    eb=max(abs(x.energy_balance_error) for x in ks)
    delta=max(abs(pur-100*k.purity),abs(rec-100*k.recovery))
    valid=bool(res.css_reached and res.healthy and k.valid and max(ext,internal,mb,eb)<.01 and delta<.1 and
               0<pur<=100 and 0<rec<=100 and work>0 and min(feed)>0 and min(prod)>=0)
    mw=.016043 if cbm else .04401
    unit=R*273.15/101325 if cbm else mw/1000
    return dict(streams=stats,lpp_J=boost,purity=pur,recovery=rec,work=work/(3.6e6*prod[0]*unit),valid=valid,
                css=res.css_reached,cycles=res.cycles_run,mb=mb,eb=eb,external=ext,internal=internal,delta=delta,
                productivity=prod[0]*mw*86.4/(V*dt),volume=V,rho=rho,dt=dt,gas=gas,
                ledger={k:v.tolist() for k,v in ledger.items()},sha=sha(path))

def run(spec):
    tag,cid,*args=spec
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:18]
    root=O/tag
    root.mkdir(exist_ok=True,parents=True)
    dest=root/(key+'.json')
    path=root/(key+'.deck')
    if dest.exists():
        existing=json.loads(dest.read_bytes())
        if 'sha' in existing and 'lpp_J' in existing and sha(path)==existing['sha']:
            assert existing['sha']==hashlib.sha256(json.dumps(deck(cid,*args),allow_nan=False).encode()).hexdigest()
            return existing
    t=time.time()
    try:
        path.write_text(json.dumps(deck(cid,*args),allow_nan=False))
        result=simulate(path)
    except Exception as exc:
        result=dict(valid=False,error=repr(exc))
    result.update(id=cid,spec=spec,seconds=time.time()-t)
    save(dest,result)
    print(key,cid,args[:6],*[round(result.get(k,-1),4) for k in ('purity','recovery','work','external','seconds')],result.get('error',result['valid']))
    return result

def batch(specs,n):
    verify()
    assert 1<=n<=10
    with ProcessPoolExecutor(n) as pool:
        jobs=[pool.submit(run,s) for s in specs]
        return [j.result() for j in as_completed(jobs)]
