"""Pre-screening data sufficiency and numerical audit, no candidate ranking."""
import csv,json,math,os
from q3data import Q,O,C3,write,sha,labels
from harness import read,emit
from q3bed import B,CASES
def check():
    h=labels();tsd={r['id']:float(r['0']) for r in read(O/'tsd.csv')}
    core={t:{r['id']:r for r in read(O/(t+'.csv'))} for t in (C3,'ch4n2')}
    specs=[('flue','CO2 N2','hMOF',['hMOF-1003126','hMOF-5032614'],'no matched wet flue gas breakthrough, pellet kinetics, 600 MW inlet flow or installed-cost basis'),
        ('CBM','CH4 N2','ch4n2',['XILLEL_clean','DIWNAA_clean'],'confirm pure/mixture basis, pellet properties, kinetics and pressure history'),
        ('cracker','C3H6 C3H8',C3,['BEPROF_clean','MAFMAK01_clean','FIJZEE_clean','SUSZIQ_clean'],'one loading point plus Henry data cannot identify a multitemperature curve or cryogenic duty'),
        ('storage','H2','hMOF',['hMOF-5027999','hMOF-5030110'],'two 77 K g/L points. Distinguish crystal delivery from packed tank inventory')]
    rows=[]
    for case,gases,source,names,missing in specs:
        data=h if source=='hMOF' else core[source]
        for c in names:
            rows.append(dict(case=case,gas=gases,source=source,id=c,present=c in data,tsd_C=tsd.get(c),status='NO_SCREEN',missing=missing))
    emit(Q/'case_coverage.csv',rows)
    write(Q/'coverage.json',dict(nonblind_records={t:len(v) for t,v in core.items()},hmoF=len(h),XeKr='paired mixture labels only. Require separate pure-component parameters for independent IAST validation',
        table_intersections_with_tsd={t:len(v.keys() & tsd.keys()) for t,v in core.items()},
        offline='No named PMTransformer or MOFTransformer weights among 374 candidates in gaia_top5, frozen repro, local HF cache and survey_v2/v3_evidence. Not an exhaustive host search.'))
def audit():
    data=[]
    for name in CASES:
        d=json.loads((B/(name+'.json')).read_bytes())
        r=d['result']
        deck=Q/'cache/lib/skarstrom/data/decks'/(name+'.json')
        assert sha(deck.read_bytes())==r['deck_sha256']
        assert math.isclose(sum(v['J'] for v in d['streams'].values())/(3600*.04401*d['evac_mol']),r['work_kWh_t'])
        for kwh in [.04,.06,.08,.10,.12]:
            data.append(dict(case=name,usd_kwh=kwh,electricity_only_usd_t=r['work_kWh_t']*kwh,full_tea_usd_t=None))
    emit(B/'power_cost_only.csv',data)
    assert len(read(B/'calibration.csv'))==len(CASES)
    print((B/'gate.json').read_text())
if __name__=='__main__':
    check()
    if (B/'gate.json').exists():audit()
