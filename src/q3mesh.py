"""Discretisation audit for reference-only design hypotheses, not a calibration."""
from q3bed import B,run,json,mp,sha
from harness import emit
def refine(task):
    key,name,n=task
    parent=B/'design_refined'/key
    p=parent/(name+'.input.json')
    base=json.loads((parent/(name+'.json')).read_bytes())['result']
    assert sha(p.read_bytes())==base['deck_sha256'] and base['design_95_90']
    if n==80:r=base
    else:
        text=p.read_text();assert text.count('"Number_Of_Cells": 80,')==1
        dest=B/'mesh'/key/str(n);dest.mkdir(parents=True,exist_ok=True)
        deck=dest/p.name
        deck.write_text(text.replace('"Number_Of_Cells": 80,',f'"Number_Of_Cells": {n},'))
        r=run(name,deck,dest)
    return dict(key=key,parent=name,cells=n,purity_change_pp=r['purity_pct']-base['purity_pct'],
        recovery_change_pp=r['recovery_pct']-base['recovery_pct'],relative_work_change=r['work_kWh_t']/base['work_kWh_t']-1,
        **{k:r[k] for k in ['css','physics','cycles','purity_pct','recovery_pct','work_kWh_t','design_95_90','deck_sha256']})
if __name__=='__main__':
    jobs=[(k,name,n) for n in (80,120,40) for k,name in [('4600_2400','Nguyen2023_Exp_VII'),('5000_2000','Perez2019_D1')]]
    with mp.get_context('fork').Pool(4) as pool:rows=pool.map(refine,jobs)
    emit(B/'design_mesh.csv',rows)
