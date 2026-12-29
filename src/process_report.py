"""Export tabular diagnostics, constrained minima and strictly paired mesh results."""
import csv, json, statistics
from collections import defaultdict
from process_bed import O,PANEL,REF,save,sha,verify
from process_audit import cost

OBJ=['work','cost10','cost30','cost50']
def export(name,rows):
    if not rows: return
    p=O/(name+'.csv')
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)

def summarize(path):
    r=json.loads(path.read_bytes())
    tag,c,a,b,e,i,l,m,*extra=r['spec']
    assert not r.get('error'), r
    assert r['sha']==sha(path.with_suffix('.deck'))
    p=PANEL.get(c,{})
    cbm=r['gas']=='Methane'
    work=r['work']
    row=dict(id=c,task='cbm' if cbm else 'coal',tag=tag,source=path.stem,cells=m,role=p.get('provenance','reference'),
             heat=p.get('raw_heat',[None])[0],ads=a,blow=b,evac=e,pi_bar=i/1e5,pl_bar=l/1e5,
             flow=extra[1] if extra else 1,low_actual_bar=r['streams']['Evacuation Pressure Boundary Bottom'][0]/1e5,
             booster_J=r['lpp_J'],power_cost_8ct=work*.08)
    if tag in ('heat','ch4heat','margin','checkgas','heat_boundary'):
        row['heat']=extra[2]['heat'][0]
    for k in ('valid','purity','recovery','work','productivity','rho','cycles','external','internal','mb','eb','delta'):
        row[k]=r[k]
    row['hit']=r['valid'] and r['purity']>=(90 if cbm else 95) and r['recovery']>=90
    if not cbm and r['valid']:
        for price in [10,30,50]:
            tea=cost(work,r['productivity'],r['rho'],r['recovery'],price)
            assert tea['in_range']
            row['cost'+str(price)]=tea['usd_t']
    return row

def paired(rows):
    by=defaultdict(dict)
    for r in rows:
        if r['cells'] not in (40,80): continue
        key=tuple(r.get(k) for k in ('id','ads','blow','evac','pi_bar','pl_bar','flow','heat'))
        assert r['cells'] not in by[key]
        by[key][r['cells']]=r
    for k,g in by.items():
        if set(g)!={40,80}:continue
        x,r=g[40],g[80].copy()
        for name in ('purity','recovery','work','productivity'): r['d_'+name]=r[name]-x[name]
        r['mesh_ok']=x['valid'] and r['valid'] and max(abs(r['d_purity']),abs(r['d_recovery']))<.2 and abs(r['d_work']/x['work'])<.01
        r['both_hit']=r['mesh_ok'] and x['hit'] and r['hit']
        r['source40']=x['source']
        yield r

def fronts(pairs):
    by=defaultdict(list)
    for r in pairs:
        if r['both_hit'] and r['task']=='coal' and r['role'] in ('dev','reference'):
            by[r['id']].append(r)
    if not all(c in by for c in REF): return
    out=[]
    for c in sorted(by.keys()-set(REF)):
        for obj in OBJ:
            row=min(by[c],key=lambda r:r[obj])
            v=dict(id=c,objective=obj,value=row[obj],source=row['source'])
            for ref in REF:
                comp=min(by[ref],key=lambda r:r[obj])
                v[ref]=comp[obj]
                v[ref+'_source']=comp['source']
                v[ref+'_saving_pct']=100*(1-v['value']/comp[obj])
            out.append(v)
    export('savings',out)
    pts=sum(by.values(),[])
    for r in pts:
        r['pareto']=not any(all(x[k]<=r[k] for k in OBJ) and any(x[k]<r[k] for k in OBJ) for x in pts)
    export('front',pts)

def strata(rows):
    bins=[]
    for a in [200,350]:
        for lower in range(15,55,5):
            vals=[r for r in rows if r['tag']=='strata' and r['ads']==a and lower<=r['heat']<lower+5]
            ok=[r for r in vals if r['valid']]
            hits=[r for r in ok if r['hit']]
            bins.append(dict(ads=a,lower=lower,n=len(vals),valid=len(ok),hits=len(hits),ids='|'.join(x['id'] for x in hits),
                             median_work_hit=statistics.median(x['work'] for x in hits) if hits else None))
    export('strata',bins)
    return bins

if __name__=='__main__':
    verify()
    rows=[]
    for tag in ['refine','advanced','strata','fine13','more','flux','coal_mesh','cbm_mesh']:
        for path in sorted((O/tag).glob('*.json')):
            rows.append(summarize(path))
    export('cycles',rows)
    perturb=[summarize(path) for t in ['heat','ch4heat'] for path in (O/t).glob('*.json')]
    gas=[summarize(path) for tag in ['checkgas','margin'] for path in sorted((O/tag).glob('*.json'))]
    bracket=[summarize(path) for path in sorted((O/'heat_boundary').glob('*.json'))]
    export('heat_boundary',sorted(paired(bracket),key=lambda r:(r['id'],r['heat'])))
    export('gas_screen',gas)
    export('gas_mesh',list(paired(gas)))
    export('heat_sensitivity',sorted(perturb,key=lambda r:(r['id'],r['heat'])))
    grid=list(paired(rows))
    export('mesh',grid)
    fronts(grid)
    bins=strata(rows)
    save(O/'counts.json',dict(heat_cases=len(perturb)+len(bracket),gas_stress_cases=len(gas),n=len(rows),valid=sum(r['valid'] for r in rows),pairs=len(grid),mesh_hits=sum(r['both_hit'] for r in grid),
        scope='Work in kWh/t captured CO2 or kWh/Nm3 of CH4 equivalent. USD per same unit at $0.08/kWh. Productivity t/m3/day. Coal 95/90 and methane 90/90. Matched 40/80 cells, <0.2 pp purity and recovery shift and <1% work shift. Pareto over observed grid only. Preliminary first/ excluded because no LPP booster.'))
    print(len(rows),len(grid))
