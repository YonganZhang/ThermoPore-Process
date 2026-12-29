"""Postprocess the complete primary runs, freeze a deterministic shortlist and sweep."""
from q3screen import W,sha,json,emit,write,panel,jobs,output,runmany
import math
def check(root,c):
    d=json.loads((root/(c+'.json')).read_bytes());r=d['result']
    assert r['id']==c and r['deck_sha']==sha((root/(c+'.input.json')).read_bytes())
    assert math.isclose(sum(v['J'] for v in d['streams'].values()),r['power_J'])
    assert math.isclose(r['productivity_t_m3_d']*r['bed_m3']*1000/r['bed_kg'],r['productivity_mol_kg_h']*24*(.04401 if r['basis'].startswith('coal') else .016043))
    return r
def prepare():
    p=panel();rows=[check(W/a[-1],a[0]) for a in jobs(p)]
    assert len(rows)==119 and len({x['id'] for x in rows})==119
    output(rows,'baseline')
    tasks=[];cho={}
    for case in ['coal','cbm']:
        group=[r for r in rows if r['basis']==case]
        emit(W/(case+'.csv'),sorted(group,key=lambda r:r['id']))
        cand=[r for r in group if r['valid'] and r['id'] in p]
        if case=='coal':
            # If nobody passes, closest by maximum minimum fractional compliance.
            order=sorted(cand,key=lambda r:(-min(r['purity_pct']/95,r['recovery_pct']/90),r['kWh_t_CO2'],r['id']))
            chosen=['CALF-20','13X']+[r['id'] for r in order[:3]]
            for cid in chosen:
                for y in (15,4,30):
                    for pi,pl in [(5000,2000),(4600,2400),(8000,1000),(8000,3000),(8000,5000),(12000,7500),(15000,10000)]:
                        if (y,pi,pl)==(15,8000,5000):continue
                        tasks.append((cid,p.get(cid),y/100,100000,pi,pl,f'coal_{y}_{pi}_{pl}'))
        else:
            order=sorted(cand,key=lambda r:(-r['purity_pct'],-r['recovery_pct'],r['id']))
            chosen=sorted(set([r['id'] for r in order[:3]]+['XILLEL_clean','DIWNAA_clean','BEPREV01_clean']))
            for cid in chosen:
                for pi in [120000,150000,300000,400000]:
                    tasks.insert(0,(cid,p[cid],.5,1000000,pi,100000,f'cbm_{pi}'))
        cho[case]=chosen
    write(W/'shortlist.json',dict(ids=cho,policy='No baseline winner if target missed. Coal exploratory candidates maximize min(Pu/95, Re/90); CBM maximize methane purity. Include named CBM and reference adsorbents.',n=len(tasks)))
    print('baseline verified',len(rows),cho,len(tasks))
    return tasks
if __name__=='__main__':runmany(prepare(),13,'sensitivity')
