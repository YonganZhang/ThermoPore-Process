"""Nonblind deterministic screening panel and constrained EDSL projection."""
from q3data import Q,O,D,labels,permitted,write,sha
from harness import read,emit
from pathlib import Path
import numpy as np,json,zipfile,io,math
from scipy.optimize import least_squares
from families import atoms
W=Q/'screen'
AUTH='cards2-tell:a4ae384f-b4e5-4687-bf72-30fbabbb5e28'
CO2=['hMOF-'+x for x in ['1003126','5032614','7003364','7003278','5077269']]
CH4=[x+'_clean' for x in ['XILLEL','DIWNAA','BEPREV01']]
def panel(h):
    out={}
    def put(c,tag):out.setdefault(c,[]).append(tag)
    for c in CO2:put(c,'named')
    for key,k,fn in [('q2.5',20,lambda r:r['CO2_q_2.5']),('q0.1',20,lambda r:r['CO2_q_0.1']),
                     ('WC0.1-0.01',30,lambda r:r['CO2_q_0.1']-r['CO2_q_0.01'])]:
        for c in sorted(h,key=lambda c:(-fn(h[c]),c))[:k]:put(c,key)
    bins={i:[] for i in range(15,55,5)}
    for c,r in h.items():
        i=int(r.get('CO2_heat_0.1',0)//5)*5
        if i in bins and c not in out:bins[i].append(c)
    quota=min(5,(100-len(out))//8)
    for k,lst in bins.items():
        for c in sorted(lst,key=lambda c:sha(('Q3:'+c).encode()))[:quota]:put(c,f'Qst{k}')
    assert 60<=len(out)<=100
    return out
def methane_panel():
    tsd={r['id']:float(r['0']) for r in read(O/'tsd.csv')}
    d={r['id']:np.array([float(r[str(i)]) for i in range(11)]) for r in read(O/'ch4n2.csv') if tsd.get(r['id'],-1)>=300}
    eligible=[c for c,r in d.items() if np.isfinite(r[:6]).all() and np.isfinite(r[8]) and min(r[:6])>0]
    out={c:['named'] for c in CH4}
    for name,fn in [('APS',lambda r:(r[2]-r[1])*r[8]),('static10bar',lambda r:r[2])]:
        for c in sorted(eligible,key=lambda c:(-fn(d[c]),c))[:20]:out.setdefault(c,[]).append(name)
    assert set(out)<=set(eligible)
    return out,d,tsd
def project(p,q,mix=False):
    # positive common site capacities, two affinities per species. Mixture data
    # constrain a single composition path; the off-path extension is a scenario.
    def predict(x):
        par=np.exp(x).reshape(3,2)
        if mix:
            z=par[1:,:,None]*np.array(p[0])*.5
            return (par[0,:,None]*z/(1+z.sum(0))).sum(1)
        return [np.sum(par[0,:,None]*b[:,None]*v/(1+b[:,None]*v),axis=0) for b,v in zip(par[1:],p)]
    def residual(x):
        errors=np.concatenate([(a-b)/np.maximum(.02,b) for a,b in zip(predict(x),q)])
        return np.r_[errors,.002*(x[4]-x[5])]
    fits=[]
    for b1,b2 in [(100,.8),(2,.05),(30,3)]:
        x0=np.log([max(.05,max(q[0])*.35),max(.1,max(q[0])),b1,b2,.1,.03])
        fits.append(least_squares(residual,x0,bounds=(np.log([.0001]*2+[1e-8]*4),np.log([150]*2+[1e5]*4)),max_nfev=220))
    r=min(fits,key=lambda f:f.cost)
    qs=predict(r.x)
    return np.exp(r.x).reshape(3,2).tolist(),[float(np.mean(abs(a-b))) for a,b in zip(qs,q)],float(np.sqrt(np.mean(r.fun[:-1]**2)))
def main():
    W.mkdir(exist_ok=True)
    h=labels();meta=permitted()
    panels=panel(h);ch,d,tsd=methane_panel()
    assert (panels.keys()|ch.keys())<=meta.keys()
    print('panels',len(panels),len(ch))
    fallback={g:float(np.median([r[key] for r in h.values() if key in r and r[key]>0])) for g,key in [('CO2','CO2_heat_0.1'),('N2','N2_heat_0.9')]}
    result={};rows=[]
    for task,ids,f in [('coal',panels,D/'mofdb.zip'),('cbm',ch,O/'core.zip')]:
        with zipfile.ZipFile(io.BytesIO(f.read_bytes())) as z:
            for c,tags in ids.items():
                raw=z.read(c+'.cif');assert sha(raw) in meta[c]['sha256'].split('|')
                a=atoms(raw);rho=float(a.get_masses().sum()/a.get_volume()*1660.53906660)
                if task=='coal':
                    p=[np.array([.01,.05,.1,.5,2.5]),np.array([.09,.9])]
                    q=[np.array([h[c][f'{g}_q_{x:g}'] for x in v]) for g,v in zip(['CO2','N2'],p)]
                    keys=['CO2_heat_0.1','N2_heat_0.9']
                    heat=[h[c].get(k) for k in keys]
                    used=[v if v and v>0 else fallback[g] for v,g in zip(heat,['CO2','N2'])]
                else:
                    p=[np.array([.1,1.,10.])]*2;q=[d[c][:3],d[c][3:6]];heat=[None,None];used=[18.,12.]
                par,mae,rel=project(p,q,task=='cbm')
                result[c]=dict(task=task,id=c,provenance=meta[c]['role'],tags=tags,rho=rho,q=[x.tolist() for x in q],heat=used,raw_heat=heat,sites=par,fit_mae=mae,relative_rmse=rel)
                rows.append(dict(task=task,id=c,role=meta[c]['role'],selection='|'.join(tags),TSD_C=tsd.get(c),rho_crystal_kg_m3=rho,heat1=heat[0],heat2=heat[1],used_heat1=used[0],used_heat2=used[1],fit_mae1=mae[0],fit_mae2=mae[1],relative_rmse=rel,
                    q1_high=q[0][-1],q1_low=q[0][0],delta_q=(q[0][2]-q[0][0] if task=='coal' else q[0][2]-q[0][1]),static_score=q[0][2],aps=None if task=='coal' else (q[0][2]-q[0][1])*d[c][8]))
    emit(W/'panel.csv',rows);write(W/'panel.json',result)
    write(W/'authorization.json',dict(approval=AUTH,stage='Q3.2',scope='nonblind only, original calibration unchanged, 95/90 reference points are design-optimized simulations on calibrated solver',coal=len(panels),cbm=len(ch),fallback_kJ_mol=fallback,sha=sha((W/'panel.json').read_bytes())))
    print('complete',len(rows),fallback)
if __name__=='__main__':main()
