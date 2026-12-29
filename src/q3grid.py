"""Build only the missing approved development grids via official frozen functions."""
import sys,os,multiprocessing as mp,tempfile,zipfile,io,pickle,json
from pathlib import Path
from q3data import Q,O,D,permitted,sha,write,cohort
GRID=Q/'grid'
def compute(pair):
    cid,b=pair
    file=GRID/(cid+'.pkl')
    if file.is_file() and file.with_suffix('.sha').read_text()==sha(file.read_bytes()):return cid,file.with_suffix('.sha').read_text()
    with tempfile.TemporaryDirectory(dir=Q/'tmp') as t:
        p=Path(t)/(cid+'.cif');p.write_bytes(b)
        r=_process_one((cid,str(p),t))
    if not r['ok']:return cid,{'failure':r['error']}
    assert r['cif_sha']==sha(b)
    buf=pickle.dumps(tuple(r[k] for k in ['z','edges','vec','grid']),protocol=5)
    file.with_suffix('.tmp').write_bytes(buf);file.with_suffix('.tmp').replace(file)
    digest=sha(buf);file.with_suffix('.sha').write_text(digest)
    return cid,digest
def inputs(meta,task,ids):
    with zipfile.ZipFile(io.BytesIO(((O/'core.zip') if task=='ch4n2' else D/'mofdb.zip').read_bytes())) as z:
        for c in ids:
            assert c.isascii() and '/' not in c and meta[c]['role']=='dev'
            b=z.read(c+'.cif')
            assert sha(b) in meta[c]['sha256'].split('|')
            yield c,b
if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    sys.path.insert(0,os.environ['R']+'/tools')
    from prep_extra_dataset import _process_one,GRIDAY_BIN
    assert GRIDAY_BIN.is_file()
    GRID.mkdir(exist_ok=True)
    task=sys.argv[1]
    meta,p=cohort()
    assert p==json.loads((Q/'cohort.json').read_bytes())
    ids=p['ch4n2'] if task=='ch4n2' else p['independent']+p['val']+p['test']
    result={}
    with mp.get_context('fork').Pool(int(sys.argv[2])) as pool:
        for c,value in pool.imap_unordered(compute,inputs(meta,task,ids)):
            result[c]=value
            if len(result)%100==1 or isinstance(value,dict):print(len(result),c,value)
    write(GRID/(task+'.json'),result)
    assert len(ids)==len(result) and all(isinstance(v,str) for v in result.values())
    print(task,len(result))
