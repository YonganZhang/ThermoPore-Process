"""Read only allowlisted nonblind graphs. Never consult the Q3.3 key."""
import csv, io, json, os, pickle, time, zipfile, multiprocessing as mp
from pathlib import Path
from inventory import sha, write, O, D, C3
Q=Path(os.environ['Q'])
CACHE=Q/'graphs'
SPLIT='3b7152b3fdf3699bd926a161ff6d9cb312c8cd56cc4b03018cd2d0ac128c79f2'
def checked(name,digest):
    raw=(O/name).read_bytes()
    if sha(raw)!=digest: raise ValueError(name)
    return raw
def labels():
    return json.loads(checked('clean_hmof.json','85abea95e8af92b03d04adcd608d3bc6d4780d037fa98673610ebee33f9611b3'))
def permitted():
    rows=csv.DictReader(io.StringIO(checked('splits.csv',SPLIT).decode()))
    return {r['id']:r for r in rows if r['role'] in ('dev','retrospective_public_only','unresolved_audit_only')}
def cohort():
    tasks={}
    for task in [C3,'ch4n2']:
        with (O/(task+'.csv')).open() as f:
            tasks[task]=[r['id'] for r in csv.DictReader(f)]
    return cohort_from_ids(labels(), tasks)

def cohort_from_ids(hmof_ids, task_ids):
    """Rebuild membership from ID lists without requiring any targets."""
    meta=permitted()
    h=sorted(hmof_ids)
    assert len(h)==134097 and set(h)<=meta.keys()
    A=json.loads(checked('pilot.json','61a225b6201537b62fa0155f97535b441a35f98ba115393985b3066c958592f0'))['A']
    omit={meta[c]['group'] for c in A[1]+A[2]}
    fit=[c for c in h if meta[c]['role']=='dev' and meta[c]['group'] not in omit]
    assert set(A[0])<=set(fit)
    tasks={k:sorted(c for c in task_ids[k] if meta[c]['role']=='dev') for k in (C3,'ch4n2')}
    core=sorted(set().union(*tasks.values()))
    assert not {meta[c]['group'] for c in h}&{meta[c]['group'] for c in core}
    return meta,dict(full=h,independent=fit,val=A[1],test=A[2],core=core,**tasks)
def build(arg):
    from geometry import features, atoms
    key,records=arg
    dest=CACHE/(key+'.pkl')
    ids=[r[0] for r in records]
    fingerprint=sha(json.dumps([engine,ids,SPLIT]).encode())
    side=dest.with_suffix('.json')
    if dest.exists() and side.exists():
        info=json.loads(side.read_bytes())
        if fingerprint==info['inputs'] and sha(dest.read_bytes())==info['sha256']:return info
    data={}; perturbed={}
    from scipy.spatial import QhullError
    import numpy as np
    for c,raw,expected in records:
        try:
            assert sha(raw) in expected.split('|')
            a=atoms(raw)
            try:
                data[c]=features(a)
            except QhullError:
                # Jitter one primary cell only, preserving exact image translations.
                delta=np.random.default_rng(int(sha(raw)[:16],16)).uniform(-1,1,a.positions.shape)
                for amp in [1e-6,1e-5,1e-4]:
                    pert=a.copy()
                    pert.positions+=amp*delta
                    try:
                        data[c]=features(pert)
                        break
                    except QhullError:
                        if amp==1e-4:raise
                perturbed[c]=amp
                print("qhull periodic jitter A",c,amp)
        except Exception as e:
            raise RuntimeError(c) from e
    buf=pickle.dumps(data,protocol=5)
    tmp=dest.with_suffix('.tmp');tmp.write_bytes(buf);tmp.replace(dest)
    info=dict(perturbed=perturbed,file=dest.name,inputs=fingerprint,sha256=sha(buf),n=len(ids),atoms=sum(len(d[0]) for d in data.values()))
    write(side,info)
    return info
def batches(meta,pop):
    for task,archive in [('core',O/'core.zip'),('full',D/'mofdb.zip')]:
        with zipfile.ZipFile(io.BytesIO(archive.read_bytes())) as z:
            for i in range(0,len(pop[task]),256):
                yield f'{task}-{i//256:04d}',[(c,z.read(c+'.cif'),meta[c]['sha256']) for c in pop[task][i:i+256]]
def graphs(task):
    index=json.loads((Q/'index.json').read_bytes())
    for s in sorted(index['shards'],key=lambda r:r['file']):
        if s['file'].startswith(task+'-'):
            b=(CACHE/s['file']).read_bytes()
            if sha(b)!=s['sha256']:raise ValueError(s['file'])
            yield pickle.loads(b)
if __name__=='__main__':
    import geometry
    start=time.monotonic()
    CACHE.mkdir(exist_ok=True)
    engine=sha(b''.join(Path('src',n+'.py').read_bytes() for n in ['geometry','families']))
    meta,pop=cohort()
    print({k:len(v) for k,v in pop.items()})
    write(Q/'cohort.json',pop)
    shards=[]
    with mp.get_context('fork').Pool(17) as pool:
        for s in pool.imap_unordered(build,batches(meta,pop)):
            shards.append(s)
            if len(shards)%5==1:print('done',len(shards),s['file'],round(time.monotonic()-start,1))
    assert sum(s['n'] for s in shards)==len(pop['core'])+len(pop['full'])
    write(Q/'index.json',dict(shards=sorted(shards,key=lambda r:r['file']),engine=engine,cohort=sha((Q/'cohort.json').read_bytes())))
    print('indexed',len(shards))
