"""Recompute decision tables directly from the CSVs without solver dependencies."""
import csv
import math
import os
from pathlib import Path
import sys

def rows(folder,name):
    with (folder/(name+'.csv')).open() as f: return list(csv.DictReader(f))

def check(folder):
    model=folder.name
    panel=rows(folder,'process')
    data={m:{r['id']:r for r in panel if r['model']==m} for m in ('oracle',model,'spb_multi')}
    assert len(panel)==600 and all(len(d)==200 for d in data.values())
    members=rows(folder,'membership')
    def cohort(name):
        return sorted(r['id'] for r in members if r[name]=='True')
    def hit(r):
        return float(r['purity'])>=95 and float(r['recovery'])>=90
    for name in ('common','raw_clean'):
        ids=cohort(name)
        truth={c for c in ids if hit(data['oracle'][c])}
        if name=='raw_clean': assert all(data['spb_multi'][c]['raw_bad']=='False' for c in ids)
        for r in rows(folder,'classification'):
            if r['sample']!=name or r['target']!='both': continue
            pred={c for c in ids if hit(data[r['model']][c])}
            assert [int(r[k]) for k in ('tp','fp','fn')]==[len(truth&pred),len(pred-truth),len(truth-pred)]
            assert math.isclose(float(r['accuracy']),1-len(truth^pred)/len(ids))
        for r in rows(folder,'metrics'):
            if r['sample']!=name: continue
            key=r['metric']
            use=[c for c in ids if all(d[c][key] for d in data.values())]
            err=sum(abs(float(data['oracle'][c][key])-float(data[r['model']][c][key])) for c in use)
            assert len(use)==int(r['n']) and math.isclose(float(r['mae']),err/len(use))
        count=0
        for r in rows(folder,'ranking'):
            if r['sample']!=name: continue
            key=r['metric']
            pred=data[r['model']]
            use=[c for c in ids if all(d[c][key] for d in data.values())]
            best=min(float(data['oracle'][c][key]) for c in truth.intersection(use))
            order=sorted((float(pred[c][key]),c) for c in use if hit(pred[c]))
            picks=[c for _,c in order[:int(r['k'])]]
            assert '|'.join(picks)==r['proposed']
            verified=[float(data['oracle'][c][key]) for c in picks if c in truth]
            if verified: assert math.isclose(float(r['regret']),min(verified)-best,abs_tol=1e-10)
            else: assert r['regret']=='' and r['status'] in ('abstain','infeasible')
            count+=1
        assert count==32
        print(folder.parent.name,model,name,len(ids),len(truth),count,'ranking checks passed')

if __name__=='__main__':
    root=Path(os.environ['O'])/'downstream_coal_unified'
    for phase in sys.argv[1:] or ('uptake','predicted_heat'):
        for model in ('unified_4996','unified_97862'): check(root/phase/model)
