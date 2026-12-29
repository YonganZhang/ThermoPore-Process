"""Read-only external blind replay using the original 4A and 4B numerical routines."""
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import cbm_replay
from coal_replay import FALLBACK, solve, table
from process_bed import A, Q, O, save, sha, read
from process_regret import CBM, COAL

B=Q.parent/'stage3_q3_blind/blind_277'
ROOT=O/'blind_audit'
LOCK='6bea143a46b11a12216409eacf12e8146da2738044cd7e6bd01d38d024c6ad9b'
DIGESTS={'predictions.sha256':'c869f9e2955b71ad17607683ccdefd8bcf7ed4f24a370e3e778b38a94741e611',
         'frozen.sha256':'ac41c5a64e5f146bc32fcf4851166123292afd15de2dcfe9d07fb1c5ebded821',
         'opened.sha256':'203bf4c3ffdc44332bd96a0f3996d25017caaf15c1712888090299708b03ac7d',
         'preopen_source.sha256':'9385faf4c278822035ed7747572856cc67bdae99c632d5f8a35cb3b73bebed54',
         'truth.csv':'315d4860935905789c8889f855686261c5b1792e982a34b75a04abaac1e97428',
         'process_ready.csv':'3d2df50f3da917247a99412127ee11ad0ff3adfc0b5ba63109d4a1d929337eb9'}
MODELS={'hmof':('oracle','unified_4996','unified_97862','spb_multi'),
        'core':('oracle','unified','phys','spb_multi','lightgbm')}
KEYS={'hmof':COAL,'core':CBM}
HEATS=('CO2_heat_0.1','N2_heat_0.9')

def records():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    assert sha(A/'locked_blind_families.json')==LOCK
    for name,h in DIGESTS.items(): assert sha(B/name)==h
    sealed=set()
    for line in (B/'predictions.sha256').read_text().splitlines():
        h,p=line.split(maxsplit=1)
        path=Path(p)
        assert sha(path)==h
        if path.name=='pred.csv': sealed.add(path)
    assert len(sealed)==19 and sealed==set(B.glob('predictions/*/*/pred.csv'))
    ids={r['id']:r for r in read(B/'ids.csv')}
    assert len(ids)==277
    data={}
    for p in sorted(sealed):
        ds,m=p.parts[-3:-1]
        by_id={}
        for r in read(p):
            c,k=r['sample_id'],r['task']
            assert c in ids and r['fold']=='0' and int(r['seed'])==(-1 if 'ensemble' in m else 1)
            assert k not in by_id.setdefault(c,{})
            val=float(r['prediction'])
            assert math.isfinite(val)
            by_id[c][k]=val
        assert set(by_id)=={c for c in ids if c.startswith('hMOF-')==(ds=='hmof')}
        data[ds,m]=by_id
    for r in read(B/'truth.csv'):
        c,k=r['sample_id'],r['task']
        assert ids[c]['group']==r['family']
        item=data.setdefault((r['dataset'],'oracle'),{}).setdefault(c,{})
        assert k not in item
        item[k]=float(r['truth']) if r['truth'] else None
    return ids,data

def panel(ids,data):
    props={'core':{},'hmof':{}}
    for r in read(B/'process_ready.csv'):
        ds,c=r['dataset'],r['sample_id']
        assert ids[c]['group']==r['family'] and r['raw_sha256'] in ids[c]['sha256'].split('|')
        keys=KEYS[ds]
        ref=data[ds,'oracle'][c]
        positive=all(ref[k] is not None and ref[k]>0 for k in keys)
        assert positive==bool(int(r['reference_positive']))
        p=dict(id=c,rho=float(r['rho_kg_m3']),family=r['family'])
        accept=positive
        for m in MODELS[ds]:
            z=data[ds,m][c]
            q=[z[k] for k in keys]
            accept=accept and min(q)>0
            p[m]=dict(q=q,raw=q)
        assert accept==bool(int(r['common_positive']))
        if not accept: continue
        assert p['rho']>0
        if ds=='hmof':
            p['fallback']=ref[HEATS[1]] is None
            p['heat']=[ref[HEATS[0]],FALLBACK if p['fallback'] else ref[HEATS[1]]]
            p['forecast']={m:[data[ds,m][c][k] for k in HEATS] for m in MODELS[ds][1:]}
            assert all(min(h)>0 for h in [p['heat'],*p['forecast'].values()])
        props[ds][c]=p
    assert len(props['hmof'])==8 and len(props['core'])==15
    return props

def cases(props):
    for c,p in props['hmof'].items():
        for m in MODELS['hmof']:
            yield 'uptake',c,m,p
            if m!='oracle': yield 'predicted_heat',c,m,dict(p,heat=p['forecast'][m])
    for c,p in props['core'].items():
        for m in MODELS['core']: yield 'cbm',c,m,p

def replay(mode,c,m,p):
    if mode=='cbm':
        cbm_replay.ROOT=ROOT/mode
        return cbm_replay.attempt(c,p,m,p[m]['q'])
    return solve(c,m,p,ROOT/mode)

if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    props=panel(*records())
    tasks=list(cases(props))
    assert len(tasks)==131
    assert not (ROOT/'panel.json').exists(),'one-shot run already initialized'
    save(ROOT/'panel.json',props)
    for mode,c,m,p in tasks:
        (ROOT/mode/'runs'/m).mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(8) as pool:
        jobs={pool.submit(replay,*spec):spec[0] for spec in tasks}
        for i,f in enumerate(as_completed(jobs),1):
            r=f.result()
            print(i,len(tasks),jobs[f],r['id'],r['model'],r['status'],r.get('error',''),round(r['seconds'],2))
