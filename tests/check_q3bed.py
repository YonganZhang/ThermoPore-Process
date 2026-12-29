"""Do not promote an altered-pressure run to an experimental reference."""
import json,math
from q3data import Q,sha,write
from harness import emit
B=Q/'bed'
def get(path):
    d=json.loads(path.read_bytes())
    r=d['result']
    p=path.with_suffix('.input.json')
    assert sha(p.read_bytes())==r['deck_sha256']
    specific=sum(v['J'] for v in d['streams'].values())/(3600*.04401*d['evac_mol'])
    assert math.isclose(specific,r['work_kWh_t'])
    assert r['design_95_90']==(r['physics'] and r['purity_pct']>=95 and r['recovery_pct']>=90)
    return r
def collect():
    cases=[];prices=[]
    for key,name in [('4600_2400','Nguyen2023_Exp_VII'),('5000_2000','Perez2019_D1')]:
        pi,pl=[int(x)/1e5 for x in key.split('_')]
        points=[]
        for n in [40,80,120]:
            root=B/'design_refined'/key if n==80 else B/'mesh'/key/str(n)
            path=root/(name+'.json')
            r=get(path)
            assert r['css'] and r['physics']
            points.append(r)
            if n==80:
                for cost in [.04,.06,.08,.1,.12]:
                    prices.append(dict(material=r['material'],PI_bar=pi,PL_bar=pl,electricity_usd_kwh=cost,
                        electric_only_usd_t=r['work_kWh_t']*cost,installed_cost_usd=None,full_tea_usd_t=None))
        span={}
        for k in ['purity_pct','recovery_pct','work_kWh_t']:
            values=[p[k] for p in points]
            span[k]=max(values)-min(values)
        cases.append(dict(material=r['material'],PI_bar=pi,PL_bar=pl,pass_all_meshes=all(x['design_95_90'] for x in points),
            purity_margin_pp=min(x['purity_pct'] for x in points)-95,recovery_margin_pp=min(x['recovery_pct'] for x in points)-90,range_across_grids=span))
    emit(B/'design_power_cost_only.csv',prices)
    gate=json.loads((B/'gate.json').read_bytes())
    assert not gate['screening']
    write(B/'mesh_check.json',dict(cases=cases,screening=False,reason='Design conditions differ from reference experiments. Mesh agreement does not establish model-form validity or total plant economics.'))
    print(cases)
if __name__=='__main__':collect()
