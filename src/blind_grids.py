"""Official GRIDAYS preprocessing from CIF bytes alone, in a private scratch directory."""
import io,zipfile,tempfile,multiprocessing as mp,pickle,sys,os
from pathlib import Path
import numpy as np
from blind_freeze import B,H,R,verify,LOCK,create,digest
from harness import read
from inventory import sha

def grid(item):
    key,raw=item
    path=GRID/(key+'.pkl')
    if path.exists() and path.with_suffix('.sha').exists() and digest(path)==path.with_suffix('.sha').read_text():
        return key,digest(path)
    with tempfile.TemporaryDirectory(dir=B/'tmp') as tmp:
        p=Path(tmp)/(key+'.cif')
        p.write_bytes(raw)
        data=_process_one((key,str(p),tmp))
        if not data['ok']:return key,{'error':data['error'][:300]}
        assert data['cif_sha']==sha(raw) and data['grid'].shape==(24,24,24,20)
        data=tuple(data[k] for k in ('z','edges','vec','grid'))
        assert np.isfinite(data[-1]).all()
        buf=pickle.dumps(data,protocol=5)
        path.write_bytes(buf);path.with_suffix('.sha').write_text(sha(buf))
        return key,sha(buf)

if __name__=='__main__':
    verify(LOCK)
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    sys.path.insert(0,str(R/'tools'))
    from prep_extra_dataset import _process_one,GRIDAY_BIN
    assert GRIDAY_BIN.is_file()
    GRID=B/'grids';GRID.mkdir(exist_ok=True)
    with zipfile.ZipFile(io.BytesIO((B/'raw.zip').read_bytes())) as z:
        pairs=[]
        for r in read(H/'ids.csv'):
            c=r['id'];assert Path(c).name==c
            raw=z.read(c+'.cif');assert sha(raw) in r['sha256'].split('|')
            pairs.append((c,raw))
    assert len(pairs)==277
    out={}
    with mp.get_context('fork').Pool(12) as pool:
        for c,v in pool.imap_unordered(grid,pairs):
            out[c]=v
            if len(out)%25==0 or isinstance(v,dict):print(len(out),c,v)
    assert all(isinstance(v,str) for v in out.values())
    create(H/'grid.json',out)
    print('grids',len(out),digest(GRIDAY_BIN))
