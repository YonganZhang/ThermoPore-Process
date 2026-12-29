"""Independent CSV and SHA-256 acceptance check. No training or blind access."""
from pathlib import Path
import csv,math,json,os,hashlib,collections
W=Path(os.environ['Q'])/'screen'
def load(p):return json.loads((W/p).read_bytes())
def read(p):
    with (W/p).open() as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def close(a,b):assert math.isclose(float(a),float(b),rel_tol=1e-8,abs_tol=1e-10),(a,b)
def verify_beds():
    rows=read('all_beds.csv')
    pol=load('winner_policy.json')
    assert len(rows)==329+19*len(pol['extra'])
    assert len(rows)==len({(r['id'],r['y'],r['P_int_bar'],r['P_low_bar']) for r in rows})
    coal=[r for r in rows if r['component']=='CarbonDioxide']
    ch=[r for r in rows if r['component']=='Methane']
    assert len(ch)==44 and len(coal)==len(rows)-44
    assert len(read('boundary.csv'))==len(rows)
    for c in set(pol['top']+load('shortlist.json')['ids']['coal']):
        assert len({(r['y'],r['P_low_bar']) for r in rows if r['id']==c})==21
    for r in rows:
        assert r['cells']=='40' and r['T_K']=='298'
        root=W/r['basis'];name=r['id']
        assert sha(root/(name+'.input.json'))==r['deck_sha']
        doc=json.loads((root/(name+'.json')).read_bytes())
        s=doc['streams'];ev=s['Evacuation Pressure Boundary Bottom']
        assert all(str(v)==r[k] if v is not None else r[k]=='' for k,v in doc['result'].items())
        if r['valid']!='True':
            assert r['meets_target']=='False';continue
        assert r['css']==r['healthy']=='True'
        assert max(abs(float(r[k])) for k in ['energy_err','mass_err'])<.01
        assert abs(100*ev['mol']/ev['bulk']-float(r['purity_pct']))<1
        assert abs(100*ev['mol']/sum(s[k]['mol'] for k in ['Feed 1 inlet','Feed 2 inlet'])-float(r['recovery_pct']))<1
        gas=r['component']=='Methane'
        check=float(r['purity_pct'])>=90 if gas else float(r['purity_pct'])>=95 and float(r['recovery_pct'])>=90
        assert str(check)==r['meets_target']
        J=sum(e['J'] for e in s.values())
        denom=ev['mol']*(8.314462618*273.15/101325 if gas else .04401/1000)
        close(J/(denom*3.6e6),r['kWh_Nm3_CH4' if gas else 'kWh_t_CO2'])
        for ct in (4,6,8,10,12):
            close(J/(denom*3.6e6)*ct/100,r['power_USD_per_'+('Nm3' if gas else 't')+f'_{ct}ct'])
    return dict(n=len(rows),valid=sum(r['valid']=='True' for r in rows),coal_valid=sum(r['valid']=='True' for r in coal),ch4_valid=sum(r['valid']=='True' for r in ch),retry_used=sum(r['basis'].endswith('_retry') for r in rows),methane_pass=sum(r['meets_target']=='True' for r in ch))
def verify_tea(total):
    a=load('tea_assumptions.json')
    cost=read('tea_sensitivity.csv')
    caps={(r['id'],r['basis'],r['sorbent_USD_kg']):r for r in read('tea_capital.csv')}
    assert len(caps)==(total+2)*len(a['sorbent_USD_kg'])
    assert len(cost)==len(caps)*len(a['power_USD_kWh'])
    for r in cost:
        cap=caps[(r['id'],r['basis'],r['sorbent_USD_kg'])]
        assert r['label']==cap['label']=='parametric literature estimate'
        close(sum(float(cap[k]) for k in ('annualized_capital_USD_t','fixed_USD_t','inventory_USD_t'))+float(r['electricity_USD_t']),r['total_USD_t'])
        close(float(r['power_USD_kWh'])*float(cap['kWh_t']),r['electricity_USD_t'])
        for price in a['carbon_USD_t']:
            margin=r[f'conditional_margin_at_{price}_USD_t']
            if cap['meets_target']==cap['size_in_range']=='True':close(margin,price*(1-.0008*float(cap['kWh_t']))-float(r['total_USD_t']))
            else:assert not margin
    return dict(capital=len(caps),sensitivity=len(cost),outside_proxy_range=sum(r['size_in_range']=='False' for r in caps.values()))
def storage():
    n=ok=zero=negative=0;ids=set()
    with (W/'hydrogen/library.csv').open() as f:
        for r in csv.DictReader(f):
            n+=1;ids.add(r['id'])
            hi,lo=[float(r[k]) for k in ('g_L_100bar','g_L_2bar')]
            close(hi-lo,r['usable_g_L'])
            if hi<=0:zero+=1
            elif hi<lo:negative+=1
            assert (r['valid']=='True')==(hi>0 and 0<=lo<=hi)
            ok+=r['valid']=='True'
    assert n==len(ids)==134097 and ok==131385 and ok+zero+negative==n
    for r in read('hydrogen/range_scenarios.csv'):
        close(float(r['equivalent_km'])*float(r['H2_kg_per_100km'])/100,r['deliverable_kg'])
    return dict(n=n,valid=ok,nonpositive_high=zero,negative_delivery_positive_high=negative)
def cracker():
    rows=read('cracker/inversion.csv')
    valid=[r for r in rows if r['S_1bar']]
    assert len(rows)==1693 and len(valid)==1690
    assert all(abs(float(r['feed_y8_inferred'])-.15)<1e-6 for r in valid)
    assert sum((float(r['S_inf'])-1)*(float(r['S_1bar'])-1)<0 for r in valid)==131
    scenarios=read('cracker_scenarios.csv')
    assert len(scenarios)==48 and all(not r['matched_saving_pct'] for r in scenarios)
    return load('cracker_summary.json')
def manifest(name,files):
    lines=[f'{sha(p)}  {p}' for p in sorted(files)]
    (W/name).write_text('\n'.join(lines)+'\n')
    return len(lines)
def main():
    beds=verify_beds()
    report=dict(beds=beds,tea=verify_tea(beds['coal_valid']),H2=storage(),C3=cracker())
    assert 'OK' in (W/'unit.log').read_text()
    (W/'verified.json').write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')
    files=[p for p in W.rglob('*') if p.is_file() and p.suffix in ['.json','.csv','.log'] and 'probe' not in p.parts]
    files.extend(Path('src').glob('q3*.py'));files.extend(Path('scripts').glob('q3*.sh'))
    files.extend([Path(__file__).resolve(),Path('tests/test_q3screen.py'),Path('configs/q3.json')])
    n=manifest('evidence.sha256',files)
    print('screen verified',n,report)
if __name__=='__main__':main()
