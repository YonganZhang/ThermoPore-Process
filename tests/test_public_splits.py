import csv
import os
import json
from pathlib import Path

ROOT=Path(os.environ['Q'])

def rows(file):
    with (ROOT/file).open() as stream:
        return list(csv.DictReader(stream))

def test_released_membership():
    ids=rows('splits.csv')
    blind=rows('blind_ids.csv')
    assert sorted((r for r in ids if r['role']=='blind'), key=lambda r:r['id'])==sorted(blind,key=lambda r:r['id'])
    groups=json.loads((ROOT/'locked_blind_families.json').read_text())['groups']
    assert len(blind)==277 and len(groups)==236
    assert {(r['id'],r['group']) for r in blind}=={(c,g) for g,v in groups.items() for c in v}
    dev=[r for r in ids if r['role']!='blind']
    for k in ['id','group','sha256']:
        values=lambda rows:{v for r in rows for v in r[k].split('|') if v}
        assert not values(blind)&values(dev)
    cohort=json.loads((ROOT/'cohort.json').read_text())
    sub=json.loads((ROOT/'matched_4b.json').read_text())
    assert len(sub['independent'])==4996 and set(sub['independent'])<set(cohort['independent'])
    assert all(cohort[k]==sub[k] for k in ['val','test'])
    cross=rows('cross_family_folds.csv')
    assert len(cross)==20899
    folds={}
    for r in cross:
        for field in ('group','sha256'):
            assert folds.setdefault((r['dataset'],r[field]),r['fold'])==r['fold']
