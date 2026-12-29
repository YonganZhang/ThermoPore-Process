"""No outcome decoder. Preserve the frozen coordinate, descriptor and probe conventions."""
import ctypes as ct
import io,pickle,re,zipfile,sys
from pathlib import Path
import numpy as np
import torch
from arch_data import gpu
from arch_lj import compute,expand,samples,summarize
from arch_unified_data import Flat,get_batch
from arch_unified import Unified
from blind_freeze import A,B,D,H,X,LOCK,verify,jsonfile,create,digest
from harness import read,restore
from inventory import sha

FIELDS=('pld','lcd','void_fraction','surface_area_m2g','surface_area_m2cm3')
LIB=A/'cache/lj.so'

def geom(ids):
    with zipfile.ZipFile(io.BytesIO((D/'mofdb.zip').read_bytes())) as z:
        def extract(c):
            # Restrict extraction to the five structural descriptors used in development.
            raw=z.read(c+'.json')
            values=[]
            for key in FIELDS:
                v=re.findall(rb'"'+key.encode()+rb'"\s*:\s*([-0-9.eE+]+)',raw)
                assert len(v)==1,(key,c)
                values.append(float(v[0]))
            return values
        return np.asarray([extract(c) for c in ids],dtype='f')

def shards(cross):
    info=jsonfile((X if cross else H)/'packed.json')
    for name,h in info['files'].items():
        data=(B/('packed_x' if cross else 'packed_b')/name).read_bytes()
        assert sha(data)==h
        yield pickle.loads(data)

def encoder(size):
    path=A/'unified'/f'unified_{size}'
    verify(path/'best.pt')
    model=Unified(171).cuda().eval().requires_grad_(False)
    ck=restore(path)
    assert (ck['size'],ck['seed'])==(size,1)
    model.load_state_dict(ck['state'],strict=True)
    return model

def probe(data,fn,points,c3=False):
    cells=np.stack([v[4] for v in data])
    arr=[expand(v[3],v[4],13.55 if c3 else 12.) for v in data]
    offsets=np.cumsum([0]+list(map(len,arr)),dtype='i')
    y=compute(fn,np.concatenate(arr),offsets,cells,points,c3)
    z=summarize(y,c3).cpu().numpy()
    assert np.isfinite(z).all()
    return z

def make_inputs(data,geometry,fn,pts):
    stats,n,e=[np.stack([v[i] for v in data]) for i in range(3)]
    x=np.c_[stats,probe(data,fn,pts),geometry]
    assert x.shape==(len(data),171) and x.dtype==np.float32 and np.isfinite(x).all()
    return x,n,e

def graph(data):
    return Flat([r[-1] for r in data],'cuda')

def tensor(arr):
    return tuple(torch.as_tensor(x,device='cuda') for x in arr)

@torch.inference_mode()
def main(cross):
    info=gpu();torch.set_num_threads(2)
    verify(LOCK);verify(Path('src/arch_lj.cu').absolute())
    fn=ct.CDLL(str(LIB)).insertion
    out=X if cross else H
    dest=B/('cross_features.npz' if cross else 'blind_features.npz')
    assert not dest.exists()
    ids=[];parts=[]
    if cross:
        net=encoder(97862)
        pts=torch.tensor(samples(13),device='cuda')
        for i,d in enumerate(shards(True)):
            data=list(d.values())
            arr=make_inputs(data,np.zeros((len(data),5),'f'),fn,pts)
            g=graph(data);t=tensor(arr)
            em=torch.cat([net.features(*get_batch(t,g,j)) for j in np.array_split(np.arange(len(data)),4)])
            assert em.isfinite().all()
            ids.extend(d)
            parts.append(np.c_[arr[0],em.cpu().numpy()])
            if i%10==0:print('embedded',len(ids))
        assert len(ids)==len(set(ids))==jsonfile(X/'packed.json')['n']
        np.savez(dest,ids=ids,x=np.vstack(parts))
    else:
        d={k:v for shard in shards(False) for k,v in shard.items()}
        assert set(d)=={r['id'] for r in read(H/'ids.csv')}
        hm=sorted(c for c in d if c.startswith('hMOF-'))
        core=sorted(set(d)-set(hm))
        ids=hm+core
        for sub,power in [(hm,13),(core,15)]:
            geo=geom(sub) if sub==hm else np.zeros((len(sub),5),'f')
            parts.append(make_inputs([d[c] for c in sub],geo,fn,torch.tensor(samples(power),device='cuda')))
        x,n,e=[np.concatenate(arr) for arr in zip(*parts,strict=True)]
        lj=probe([d[c] for c in core],fn,torch.tensor(samples(17),device='cuda'),True)
        np.savez(dest,ids=ids,x=x,n=n,e=e,c3=lj)
    create(out/'features.json',dict(n=len(ids),gpu=info,peak=torch.cuda.max_memory_reserved(),file=digest(dest),lj=digest(LIB),engine=digest(Path(__file__)),packed=digest(out/'packed.json')))
    print('finished',len(ids))
if __name__=='__main__':main(sys.argv[1]=='cross')
