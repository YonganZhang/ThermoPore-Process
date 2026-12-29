"""Verify all frozen objects by digest and freeze the independent audit deliverables."""
import hashlib
import json
import math
import zipfile
from pathlib import Path
from blind_replay import A,B,ROOT,read,sha,save,table
from blind_integrity import load
from coal_metrics import write_manifest

def features():
    from families import atoms
    ids={r['id']:r for r in read(B/'ids.csv')}
    members=load(B/'inference.json')['models']
    frozen={line.split(maxsplit=1)[1]:line.split()[0] for line in (B/'frozen.sha256').read_text().splitlines()}
    assert all(frozen[k]==v for k,v in members.items())
    archive=B.parent/'raw.zip'
    packed=load(B/'packed.json')
    assert sha(archive)==packed['source']
    for k,h in packed['files'].items(): assert sha(B.parent/'packed_b'/k)==h
    assert sha(B.parent/'blind_features.npz')==load(B/'features.json')['file']
    grids=load(B/'grid.json')
    assert grids.keys()==ids.keys()
    for c,h in grids.items():
        assert sha(B.parent/'grids'/(c+'.pkl'))==h==(B.parent/'grids'/(c+'.sha')).read_text().strip()
    panel={r['sample_id']:r for r in read(B/'process_ready.csv')}
    densities=[]
    with zipfile.ZipFile(archive) as z:
        for c,record in ids.items():
            raw=z.read(c+'.cif')
            h=hashlib.sha256(raw).hexdigest()
            assert h in record['sha256'].split('|')
            if c in panel:
                assert panel[c]['raw_sha256']==h
                x=atoms(raw)
                density=float(x.get_masses().sum()/x.get_volume()*1660.53906660)
                diff=abs(density-float(panel[c]['rho_kg_m3']))
                densities.append(dict(id=c,recomputed=density,reported=panel[c]['rho_kg_m3'],difference=diff))
    table('density',densities,ROOT)
    assert max(r['difference'] for r in densities)<1e-5
    save(ROOT/'features.json',dict(grids=len(grids),crystals=len(ids),density=len(densities),
                                  weights_linked_to_freeze=len(members),packed_files=len(packed['files'])))

def finish():
    audit=load(ROOT/'audit.json')
    assert all(sha(B/k)==h for k,h in audit['source_hashes'].items())
    checks=(ROOT/'frozen_check.txt').read_text().splitlines()
    manifest=(B/'frozen.sha256').read_text().splitlines()
    assert len(checks)==len(manifest)==626
    assert checks==[line.split(maxsplit=1)[1]+': OK' for line in manifest]
    assert '"status": "completed"' in (ROOT/'hash.log').read_text()
    files=sorted(ROOT.glob('*/runs/*/*.json'))+sorted(ROOT.glob('*/runs/*/*.deck'))
    assert len(files)==262
    base=Path(__file__).resolve().parents[1]
    code=['scripts/process_audit.sh','tests/test_blind_audit.py']+['src/'+name+'.py' for name in (
         'blind_finish','blind_integrity','blind_replay','blind_process','cbm_replay','coal_replay','coal_metrics',
         'cbm_metrics','unified_metrics','process_bed','process_audit','process_regret','families')]
    save(ROOT/'provenance.json',dict(files_verified=len(checks),source=str(B),inputs=audit['source_hashes'],
        code={p:sha(base/p) for p in code},workflow='Read-only blind prediction audit. No updates to trained parameters. Frozen 4A and 4B isotherm projections and cycles.'))
    write_manifest(ROOT,files+[ROOT/'frozen_check.txt'])

if __name__=='__main__':
    import sys
    if sys.argv[1:]==['features']: features()
    else: finish()
