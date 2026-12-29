"""C3 table audit and explicitly underidentified 50/50 non-isothermal scenarios."""
from q3screen import W,make,walk,setv,ptr,work,write,emit,sha,ProcessPoolExecutor,as_completed
from q3data import O,C3,permitted
from q3panel import atoms
from harness import read
import math,numpy as np,json,zipfile,os
FLOW=int(os.environ.get('Q3_C3_FLOW','1'))
C=W/('cracker' if FLOW==1 else f'cracker_flow{FLOW}')
NAMED=['BEPROF_clean','MAFMAK01_clean','FIJZEE_clean','SUSZIQ_clean']
def model(r,beta,hscale):
    # At 15/85 and 1 bar each site's q fraction is w, propane share x.
    # Henry-weighted propane share is sum(w*x*D)/sum(w*D), D=1+sum(y*b).
    q8,q6,s1,_,k8,k6,sinf=r
    q=q8+q6;f=q8/q;finf=.15*sinf/(.15*sinf+.85)
    d=(.15*k8+.85*k6)*1e5/q if np.isfinite(k8+k6) else hscale
    assert d>1
    D2=1+min(1.,.1*(d-1))
    D1=(d-(1-beta)*D2)/beta
    x1=(finf*d-f*D2)/(beta*(D1-D2));x2=(f-beta*x1)/(1-beta)
    assert 0<min(x1,x2)<=max(x1,x2)<1
    A=np.array([D1-1,D2-1]);x=np.array([x1,x2])
    m=q*np.array([beta,1-beta])*(1+A)/A
    b8=x*A/.15;b6=(1-x)*A/.85
    assert math.isclose((m@b8)/(m@b6),sinf,rel_tol=1e-7)
    assert np.allclose([m@(.15*b8/(1+A)),m@(.85*b6/(1+A))],[q8,q6])
    return np.stack([m,b8,b6]).tolist(),float(d)
def audit():
    cdata={r['id']:[float(r[str(i)]) for i in range(7)] for r in read(O/(C3+'.csv'))}
    meta=permitted();assert cdata.keys()<=meta.keys()
    tsd={r['id']:float(r['0']) for r in read(O/'tsd.csv')}
    rows=[]
    for cid,r in sorted(cdata.items()):
        q8,q6,s1,_,k8,k6,sinf=r
        ratio=q8/q6/s1 if s1>0 and q6>0 else None
        if ratio:assert abs(ratio-15/85)<1e-6
        rows.append(dict(id=cid,role=meta[cid]['role'],tsd_C=tsd.get(cid),eligible=tsd.get(cid,0)>=300,
             S_inf=sinf,S_1bar=s1 if ratio else None,feed_y8_inferred=ratio/(1+ratio) if ratio else None,
             class_1bar='missing' if not ratio else '8to6' if sinf>1>s1 else '6to8' if sinf<1<s1 else 'same_or_tie',
             reversal=(sinf-1)*(s1-1)<0 if ratio else None,collapsed_10pct=abs(s1-1)<.1 if ratio else None))
    emit(C/'inversion.csv',rows)
    groups={}
    for group,subset in [('all_nonblind',rows),('tsd300',[r for r in rows if r['eligible']])]:
        valid=[r for r in subset if r['S_1bar'] is not None]
        groups[group]=dict(n=len(subset),finite=len(valid),reversals=sum(r['reversal'] for r in valid),propane_to_propylene=sum(r['class_1bar']=='8to6' for r in valid),propylene_to_propane=sum(r['class_1bar']=='6to8' for r in valid))
    write(C/'audit.json',dict(counts=groups,reported_y8=.15,feed_basis='inferred from all finite q8/q6/S values',reference_duty_GJ_t=[7.,13.5],reference='https://doi.org/10.1002/anie.202218590',reversible_complete_split_GJ_per_t_C3H6=2*8.314462618*298*math.log(2)/.04208/1e6,
        limitation='One tabulated composition and pressure. No product-purity-matched savings claim. 50/50 projections from nonunique site fits. Observed data not reclassified as equimolar.'))
    print('audit',groups)
    tasks=[]
    with zipfile.ZipFile(O/'core.zip') as z:
        for cid in NAMED:
            raw=z.read(cid+'.cif');assert sha(raw) in meta[cid]['sha256'].split('|')
            a=atoms(raw);rho=float(a.get_masses().sum()/a.get_volume()*1660.5390666)
            for beta in [.1,.3]:
                for scale in ([None] if np.isfinite(cdata[cid][4]+cdata[cid][5]) else [5.,25.,100.]):
                    sites,used=model(cdata[cid],beta,scale)
                    for pl in [5000,10000]:
                        tasks.append((cid,dict(id=cid,task='cracker',rho=rho,sites=sites,heat=[30.,30.]),beta,used,pl,tsd.get(cid),scale is not None))
    return tasks
def run(t):
    import skarstrom as sk
    cid,row,beta,d,pl,tsd,missing=t
    obj=make(cid,row,.50,1e5,2e4,pl)
    # Use Skarstrom's actual gas identifiers, not CO2/N2 surrogates.
    obj=json.loads(json.dumps(obj).replace('CarbonDioxide','Propane').replace('Nitrogen','Propylene'))
    for name in ['Gas_Heat_Capacity','Adsorbed_Heat_Capacity']:
        for v in obj['value0']['Fluid'][name]:setv(v['value'],73.6 if v['key']=='Propane' else 64.)
    for step in obj['value0']['Cycle']['Step_List'][:2]:
        stream=ptr(ptr(step['Bottom_Boundary_Condition'])['Boundary_Stream_List'][0])
        node=ptr(ptr(stream['Boundary_Flow'])['Profile'])['Constant_Value']
        setv(node,node['Value']*FLOW)
    stem=f'{cid}_{beta}_{d:.4f}_{pl}'
    p=C/(stem+'.input.json');p.write_text(json.dumps(obj))
    simulation=sk.Simulation(str(p));res=simulation.run()
    if not res.ok:raise RuntimeError(res.message)
    light=prod=feed=J=0.
    for s in simulation.streams():
        i,n=s['step'],s['name']
        if i==4 or 'LPP' in n:continue
        def get(v,c=None):return simulation.stream_series(i,n,v,c)
        f=get('molar_flow_rate');y=get('mole_fraction','Propylene').values
        rate=f.values*(-1 if i==3 else 1)
        amount=float(np.trapezoid(rate*y,f.time))
        if i<2 and 'ambient' in n.lower():
            prod+=amount;light+=float(np.trapezoid(rate,f.time));continue
        if i<2:
            assert 'inlet' in n.lower(),n
            feed+=amount
        J+=work(get('pressure').values,rate,get('temperature').values,f.time,i<2)
    balance=max(abs(k.mass_balance_error) for k in simulation.kpis(cycle=-1))
    ee=max(abs(k.energy_balance_error) for k in simulation.kpis(cycle=-1))
    valid=bool(res.healthy and res.css_reached and balance<.01 and ee<.01 and 0<prod<=min(light,feed)*1.00001)
    duty=J/(prod*.04208*1e6) if prod>0 else None
    result=dict(id=cid,flow_factor=FLOW,tsd_C=tsd,eligible=bool(tsd and tsd>=300),beta=beta,Kmix_per_q=d,Kmix_assumed=missing,feed_y8=.5,P_bar=1,PL_bar=pl/1e5,temperature_K=298,heat_assumed_kJ_mol=30,cycles=res.cycles_run,css=res.css_reached,valid=valid,mass_err=balance,energy_err=ee,
        light_C3H6_pct=100*prod/light if light>0 else None,recovery_pct=100*prod/feed,feed6_mol=feed,light6_mol=prod,light_total_mol=light,J=J,
        kWh_t_C3H6=duty/.0036 if duty else None,GJ_e_t_C3H6=duty,matched_saving_pct=None,sha256=sha(p.read_bytes()))
    write(C/(stem+'.json'),result)
    return result
if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    C.mkdir(exist_ok=True,parents=True)
    tasks=audit();results=[];errors=[]
    if FLOW!=1:
        tasks=[t for t in tasks if not t[-1] or t[3]==25.]
    with ProcessPoolExecutor(max_workers=5 if FLOW==1 else 3) as pool:
        jobs={pool.submit(run,t):t for t in tasks}
        for fut in as_completed(jobs):
            try:
                r=fut.result();results.append(r);print(len(results),r['id'],r['valid'],r['light_C3H6_pct'],r['recovery_pct'])
            except Exception as e:
                print('ERROR',repr(e));errors.append([jobs[fut][0],repr(e)])
            write(C/'status.json',dict(n=len(results),expected=len(tasks),errors=errors))
    if results:emit(C/'scenario.csv',sorted(results,key=lambda x:(x['id'],x['beta'],x['Kmix_per_q'],x['PL_bar'])))
    if errors:raise RuntimeError(errors)
