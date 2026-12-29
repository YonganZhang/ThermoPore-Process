"""No blind labels decoded. Descriptive audit includes retrospective IDs, pilot never does."""
from inventory import *
from lock import load,verify
import numpy as np
from scipy.stats import spearmanr,kendalltau
import math
def table(rows,name):
    with (O/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
def index():
    lock=verify()
    ids={}; seen={}; groups={}; overlap=0
    blind=set(sum(lock['groups'].values(),[]))
    for r in csv.DictReader((O/'splits.csv').open()):
        i=r['id']; k=r['fold']
        assert i not in ids and ((i in blind)==(k=='blind'))
        assert groups.setdefault(r['group'],k)==k
        for h in r['sha256'].split('|'):assert seen.setdefault(h,k)==k
        ids[i]=r
    t,_=load('benchmark_ids.json')
    a=set(t[C3]['train'])&set(t['ch4n2']['test'])
    assert len(a)==119
    print('split checks',len(ids),len(groups),len(seen),'blind',len(blind))
    return ids,blind
def grab(blind):
    data=collections.defaultdict(dict)
    for name,base,b in archive():
        if name not in ['hmof','ch4n2',C3,'tsd','coremof','heat'] or not base.endswith('.csv'):continue
        rows=b.splitlines()
        for row in rows[1:]:
            if not row:continue
            i=row.partition(b',')[0].decode().strip('"')
            if i in blind:continue
            assert i not in data[name]
            data[name][i]=[float(x or 'nan') for x in next(csv.reader([row.decode()]))[1:]]
    return data
def hmof(ids,blind,bench):
    import orjson
    hm=load('hmof_ids.json')
    seen=set(); quarantine=[]; values={}; dropped=collections.Counter()
    with zipfile.ZipFile(io.BytesIO((D/'mofdb.zip').read_bytes())) as z:
        for cid in sorted(hm,key=lambda c:(ids[c]['role']!='retrospective_public_only',c)):
            if cid in blind:continue
            obj=orjson.loads(z.read(cid+'.json'));assert obj['name']==cid
            rec={}
            for kind,suffix in [('isotherms','q'),('heats','heat')]:
                for x in obj[kind]:
                    gases=[a['formula'] for a in x['adsorbates']]
                    if len(gases)>1 and suffix=='heat':continue
                    for a in x['isotherm_data']:
                        p=float(a['pressure'])
                        if p==35:continue
                        assert x['pressureUnits']=='bar'
                        for sp in a['species_data']:
                            g=dict(CarbonDioxide='CO2',Methane='CH4',Nitrogen='N2',Hydrogen='H2',Xenon='Xe',Krypton='Kr')[sp['name']]
                            assert x['temperature']==dict(CO2=298,CH4=298,N2=298,H2=77,Xe=273,Kr=273)[g]
                            assert x['adsorptionUnits'].lower()==('kj/mol' if suffix=='heat' else 'g/l' if g=='H2' else 'mol/kg')
                            rec[f'{g}_{suffix}_{p:g}']=sp['adsorption']
            if cid in bench:
                for col,y in zip(['CO2_q_2.5','CH4_q_2.5','N2_q_0.9','H2_q_2','Kr_q_10','Xe_q_10'],bench[cid],strict=True):
                    v=rec.get(col,float('nan'))
                    if not math.isfinite(y) or not math.isclose(v,y,abs_tol=1e-5):
                        quarantine.append(dict(id=cid,column=col,csv=y,zip=v,reason='missing' if not math.isfinite(y) else 'conflict'))
            values[cid]=rec
    # Eliminate all aliases of conflicting or incomplete benchmark IDs.
    excluded={x['id'] for x in quarantine}
    suspect={s for c in excluded for s in hm[c][::2] if s}
    clean={}
    for c in values:
        keys=set(hm[c][::2])-{None}
        if keys&suspect:dropped['quarantine']+=1;continue
        if keys&seen:dropped['duplicate']+=1;continue
        clean[c]=values[c];seen.update(keys)
    table(quarantine,'quarantine.csv')
    print('quarantine',len(excluded),dropped,len(clean))
    return clean,dict(dropped)
def stats(name,d,hi,lo,base,gas,metric):
    def get(key):return np.array([r.get(key,np.nan) for r in d.values()],float)
    a=get(gas+'_q_'+hi); b=get(gas+'_q_'+lo); static=get(gas+'_q_'+base)
    q=get(gas+'_heat_'+hi); delta=a-b
    if metric=='APS':delta=delta*get('S')
    ok=np.isfinite(a+b+static+delta)&(a>=0)&(b>=0)
    y=delta[ok];x=static[ok];r=np.divide(b[ok],a[ok],out=np.full(len(y),np.nan),where=a[ok]>0);h=q[ok]; valid=np.isfinite(h+r)
    n=len(y); k=min(n,50)
    ii=np.argsort(-x,kind='stable')[:k]; jj=np.argsort(-y,kind='stable')[:k]
    return dict(window=name,gas=gas,high_bar=hi,low_bar=lo,static_bar=base,score=metric,unit='g/L' if gas=='H2' else 'mol/kg',n=n,excluded=len(d)-n,negative_delta=int((y<0).sum()),overlap50=len(set(ii)&set(jj)),static_mean=float(x.mean()),score_mean=float(y.mean()),spearman=float(spearmanr(x,y).statistic),kendall=float(kendalltau(x,y).statistic),regret50=float(1-y[ii].mean()/y[jj].mean()),retention_n=int(np.isfinite(r).sum()),retention_median=float(np.nanmedian(r)),heat_pairs=int(valid.sum()),heat_retention_rho=float(spearmanr(h[valid],r[valid]).statistic) if valid.sum()>2 else None)
def main():
    ids,blind=index();b=grab(blind)
    h,drop=hmof(ids,blind,b['hmof'])
    core={c:{'CH4_q_10':v[2],'CH4_q_1':v[1],'S':v[8]} for c,v in sorted(b['ch4n2'].items())}
    summarize(h,core,blind,drop)
    write(O/'clean_hmof.json',h)
    for name,rows in b.items():
        cols=list(range(len(next(iter(rows.values())))))
        table([dict(id=c,**{str(i):v[i] for i in cols}) for c,v in sorted(rows.items())],name+'.csv')
def summarize(h,core,blind,drop):
    s=[stats(n,h,p,l,ref,g,'working_capacity') for n,g,p,l,ref in [
        ('methane','CH4','4.5','0.5','4.5'),('hydrogen','H2','100','2','100'),('PSA','CO2','2.5','0.1','2.5'),('VSA','CO2','0.5','0.05','0.5'),('flue','CO2','0.1','0.01','2.5'),('flue_same','CO2','0.1','0.01','0.1')]]
    s.extend(stats('CoRE_CH4N2',core,'10','1','10','CH4',m) for m in ('working_capacity','APS'))
    table(s,'disconnect.csv')
    write(O/'disconnect.json',dict(rows=s,blind_excluded=len(blind),hmof_clean=len(h),dropped=drop,definition='nonblind including retrospective. APS=CH4 working capacity * 10 bar uptake ratio. Heat at high pressure vs low/high retention. No mixed CO2 APS available. Ties lexical ID.',lock=sha((O/'lock.sha256').read_bytes()),cross_fold_sha=0,cross_fold_id=0,legacy_B_train_C_test=119))
    print('done',[(r['window'],r['n'],r['overlap50']) for r in s])
if __name__=='__main__':main()
