"""Label-free periodic graphs plus fixed grouping fingerprints."""
import io,zipfile,pickle,multiprocessing as mp,sys,os,math
from collections import Counter
import numpy as np
from scipy.spatial import QhullError,cKDTree
from blind_freeze import H,X,B,O,LOCK,verify,jsonfile,create,digest
from blind_inventory import CROSS
from arch_prepare import compact,UFF
from arch_unified_cache import compress
from families import atoms,images
from geometry import features
from inventory import sha
from harness import read

def sequence(a):
    # Periodic coordination sequence on Si, using bridging oxygen sites.
    pos=a.positions;cell=a.cell.array;inv=np.linalg.inv(cell)
    si=np.flatnonzero(a.numbers==14)
    assert len(si) and (a.numbers==8).sum()==2*len(si)
    ix,p=images(pos,cell,2.3)
    offset=np.rint((p-pos[ix])@inv).astype(int)
    oxy=np.flatnonzero(a.numbers[ix]==8)
    dd,near=cKDTree(p[oxy]).query(pos[si],k=4)
    contacts=oxy[near]
    back={}
    for i,row in enumerate(contacts):
        for n in row:back.setdefault(ix[n],[]).append((i,offset[n]))
    adj=[[] for _ in si]
    for pairs in back.values():
        for i,u in pairs:
            for j,v in pairs:
                if i!=j or np.any(u!=v):
                    adj[i].append((j,*map(int,u-v)))
    # If the nominal four-connected model breaks down, use a geometry group.
    if dd.max()>2.3 or any(len(x)!=4 for x in adj):
        return 'dist_'+sha(np.sort(dd.round(3).ravel()).tobytes())
    counts=Counter()
    for i in range(len(si)):
        prev={(i,0,0,0)};seen=prev.copy();seq=[]
        for _ in range(6):
            prev={(j,x+u,y+v,z+w) for n,x,y,z in prev for j,u,v,w in adj[n]}-seen
            seq.append(len(prev));seen.update(prev)
        counts[tuple(seq)]+=1
    g=math.gcd(*counts.values())
    return 'cs_'+sha(repr(sorted((k,v//g) for k,v in counts.items())).encode())

def init():
    global z
    z=zipfile.ZipFile(io.BytesIO(blob))

def build(pair):
    key,expected=pair
    raw=z.read(key+'.cif')
    assert sha(raw)==expected
    a=atoms(raw)
    amp=0
    try: d=features(a)
    except QhullError:
        delta=np.random.default_rng(int(expected[:16],16)).uniform(-1,1,a.positions.shape)
        for amp in [1e-6,1e-5,1e-4]:
            b=a.copy();b.positions+=amp*delta
            try:
                d=features(b);break
            except QhullError:
                if amp==1e-4:raise
    stats,n,e,_=compact(d)
    xyz=np.c_[a.get_scaled_positions(),UFF[a.numbers]].astype('f')
    cs=sequence(a) if key.startswith('zeolite/') else ''
    return key,(stats,n,e,xyz,a.cell.array.astype('f'),compress(d)),cs,amp

def main(cross):
    global blob
    verify(LOCK)
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    dest=X if cross else H
    blob=(B/('cross.zip' if cross else 'raw.zip')).read_bytes()
    folder=B/('packed_x' if cross else 'packed_b');folder.mkdir(exist_ok=True)
    records=[]
    if cross:
        assert sha(blob)==jsonfile(X/'sources.json')['subset']
        t,h=jsonfile(O/'benchmark_ids.json')
        ids=set();hashes=set()
        for name in CROSS:
            unique={}
            for c in sorted(set(sum(t[name].values(),[]))):
                key=c.removesuffix('.0') if name=='zeolite' else c
                unique.setdefault(h[name][key],name+'/'+key)
            assert not hashes.intersection(unique)
            hashes.update(unique)
            for value,key in unique.items():
                assert key not in ids
                ids.add(key);records.append((key,value))
    else:
        for row in read(H/'ids.csv'):
            cid=row['id']
            records.append((cid,sha_from_blob(blob,cid,row)))
    print(len(records),cross)
    summary={};groups={};jitter={}
    with mp.get_context('fork').Pool(14 if cross else 6,init) as pool:
        buf={}
        for i,(c,v,cs,amp) in enumerate(pool.imap(build,records,chunksize=2),1):
            buf[c]=v
            if cs:groups[c]=cs
            if amp:jitter[c]=amp
            if len(buf)>=128 or i==len(records):
                p=folder/f'{len(summary):04d}.pkl'
                data=pickle.dumps(buf,protocol=5)
                p.write_bytes(data)
                summary[p.name]=sha(data)
                buf={}
                if i%1024==0 or i==len(records):print(i,flush=True)
    create(dest/'packed.json',dict(n=len(records),files=summary,jitter=jitter,source=sha(blob),engine=digest(__file_path__)))
    if cross:create(X/'coordination.json',groups)

def sha_from_blob(blob,cid,row):
    if '|' not in row['sha256']:return row['sha256']
    with zipfile.ZipFile(io.BytesIO(blob)) as f:
        h=sha(f.read(cid+'.cif'))
        assert h in row['sha256'].split('|')
        return h
if __name__=='__main__':
    from pathlib import Path
    __file_path__=Path(__file__)
    main(sys.argv[1]=='cross')
