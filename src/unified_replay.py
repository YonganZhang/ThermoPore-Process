"""4B Unified. Reuse the frozen oracle and SpbNet results, vary uptake and optionally Qst."""
import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from coal_replay import (A, COAL, EXPORT, LOCK, O, Q, ROOT as OLD, SCENARIO, TEMPLATE,
                         quality, read, save, sha, solve)
from process_regret import load_predictions

ROOT=O/'downstream_coal_unified'
UP=EXPORT.parent/'export_for_process_4b_unified'
UP_SHA='16dd6023d452c454c00afa5d9ae39e06e877a6f7d903ca36b20756a870f4197f'
BASE_SHA='64a18826cab65a2f2809cb13b2e6a6e472810b79ce888f7aac893970ba6b587c'
MODELS=('unified_4996','unified_97862')
SPB='spb_multi'
HEATS=('CO2_heat_0.1','N2_heat_0.9')
PHASES=('uptake','predicted_heat')

def check(root,digest):
    manifest=root/'SHA256SUMS'
    assert sha(manifest)==digest
    for line in manifest.read_text().splitlines():
        d,name=line.split()
        assert sha(root/name)==d,name

def prepare():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    for folder,d in [(UP,UP_SHA),(EXPORT,LOCK),(OLD,BASE_SHA)]:
        check(folder,d)
    info=json.loads((OLD/'run_info.json').read_bytes())
    assert sha(Path(info['binary']))==info['binary_sha256']
    for name,d in info['code_sha256'].items():
        assert sha(Path(__file__).resolve().parents[1]/name)==d
    assert sha(A/'splits.csv')==info['inputs'][str(A/'splits.csv')]
    panel=json.loads((OLD/'panel.json').read_bytes())
    assert panel['export']==LOCK and panel['scenario']==SCENARIO and panel['template']==sha(TEMPLATE)
    ids=panel['ids']
    original=json.loads((EXPORT/'split.json').read_bytes())
    assert sha(Q/'cohort.json')==original['hashes']['cohort']
    cohort=json.loads((Q/'cohort.json').read_bytes())
    meta=json.loads((UP/'metadata.json').read_bytes())
    assert meta['source_4b_manifest']==LOCK
    expected={c:0 for c in ids}
    assert len(ids)==200 and set(cohort['test'])==ids.keys()
    data={(r['sample_id'],r['task']):r for r in read(UP/'aligned.csv')}
    assert len(data)==2800
    for r in read(EXPORT/'aligned.csv'):
        c,k=r['sample_id'],r['task']
        assert data[c,k]['family']==r['family']==ids[c]['family']
        assert float(data[c,k][SPB])==float(r[SPB])
        assert data[c,k]['truth']==r['truth']
    roles={r['id']:r for r in read(A/'splits.csv') if r['role']=='dev'}
    for model,n in zip(MODELS,[4996,97862]):
        md=meta['models'][model]
        assert md['sizes']==[n,200,200] and md['params']==410996 and md['seed']==1
        split_path=UP.parent/'unified'/model/'split.json'
        assert sha(split_path)==md['split_sha256']
        spec=json.loads(split_path.read_bytes())
        assert spec['columns']==original['columns'] and spec['seed']==1 and spec['fold']==0
        groups={}; hashes={}
        for key,size in zip(('independent','val','test'),(n,200,200)):
            members=spec['split'][key]
            source=original['split'] if n==4996 else cohort
            assert len(members)==len(set(members))==size and set(members)==set(source[key])
            for c in members:
                group=roles[c]['group']
                assert groups.setdefault(group,key)==key
                for h in roles[c]['sha256'].split('|'):
                    assert hashes.setdefault(h,key)==key
        values,kind=load_predictions([UP/model/'pred.csv'],spec['columns'],expected,1)
        assert kind=='porecavnet_'+model and len(read(UP/model/'pred.csv'))==2800
        for c,v in values.items():
            assert v==[float(data[c,k][model]) for k in spec['columns']]
            q=v[:7]
            assert not any(quality(q).values())
            ids[c][model]=dict(q=q,raw=q)
    for c,p in ids.items():
        p['predicted_heat']={m:[float(data[c,k][m]) for k in HEATS] for m in (*MODELS,SPB)}
        assert all(math.isfinite(h) and h>0 for v in p['predicted_heat'].values() for h in v)
        assert p[SPB]['raw']==[float(data[c,k][SPB]) for k in COAL]
        assert p[SPB]['q']==[x if x>0 else 1e-8 for x in p[SPB]['raw']]
        del p['phys_4996']
    assert sum(any(quality(p[SPB]['raw']).values()) for p in ids.values())==58
    return ids

def prop_for(p,m,phase):
    assert phase in PHASES
    if phase=='predicted_heat' and m!='oracle':
        return dict(p,heat=p['predicted_heat'][m])
    return p

def run_phase(ids,phase,workers):
    root=ROOT/phase
    sources=MODELS if phase=='uptake' else (*MODELS,SPB)
    for m in sources: (root/'runs'/m).mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(workers) as pool:
        jobs=[pool.submit(solve,c,m,prop_for(p,m,phase),root)
              for c,p in sorted(ids.items()) for m in sources]
        for i,f in enumerate(as_completed(jobs),1):
            r=f.result()
            print(phase,i,len(jobs),r['id'],r['model'],r['status'],r.get('error',''),round(r['seconds'],2))
    save(root/'complete.json',dict(n=len(jobs),panel=sha(ROOT/'panel.json'),sources=list(sources)))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--phase',choices=PHASES)
    args=ap.parse_args()
    ROOT.mkdir(exist_ok=True)
    ids=prepare()
    panel=ROOT/'panel.json'
    if panel.exists(): assert json.loads(panel.read_bytes())==ids
    else: save(panel,ids)
    print('verified 200 IDs, supervised groups, full baseline manifest, 2x2800 inputs')
    for phase in ([args.phase] if args.phase else PHASES):
        run_phase(ids,phase,10 if phase=='uptake' else 9)
