"""Structure-only pass. Only the leading ID field of each CSV is consumed."""
from pathlib import Path
import os, zipfile, re, json, hashlib, collections, subprocess, io, csv
D,O=map(lambda k:Path(os.environ[k]),('D','O'))
C3='c3h6c3h8coremof'
CORE={C3,'ch4n2','coremof','tsd','aromatic','krxe','n2o2'}
def sha(b): return hashlib.sha256(b).hexdigest()
def write(path,data):
    b=(json.dumps(data,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n').encode()
    tmp=path.with_suffix('.part')
    tmp.write_bytes(b)
    tmp.replace(path)
def archive():
    # BSD tar contains Apple metadata. Read only regular files.
    import tarfile
    with tarfile.open(D/'benchmark.tar.gz','r:gz') as tf:
        for item in tf:
            parts=Path(item.name).parts
            if not item.isfile() or len(parts)<3 or parts[-1].startswith('._'):continue
            if parts[-1].startswith('benchmark.') or parts[-1].endswith('.cif'):
                yield parts[1],parts[-1],tf.extractfile(item).read()
def inventory():
    tables={}; hashes={}; core={}; names={}
    with zipfile.ZipFile(O/'core.zip','w',zipfile.ZIP_DEFLATED) as out:
        for table,base,body in archive():
            if base.endswith('.csv'):
                fold=base.split('.')[1]
                tables.setdefault(table,{})[fold]=[x.partition(b',')[0].decode().strip('"') for x in body.splitlines()[1:] if x.strip()]
            elif base.endswith('.cif'):
                cid=base[:-4]; h=sha(body)
                hashes.setdefault(table,{})[cid]=h
                if table in CORE:
                    if cid not in core:out.writestr(cid+'.cif',body)
                    assert core.setdefault(cid,h)==h
    write(O/'benchmark_ids.json',[tables,hashes])
    print('archive',len(core),list(tables))
    m={}; counts=collections.Counter()
    with zipfile.ZipFile(io.BytesIO((D/'mofdb.zip').read_bytes())) as z:
        for n in z.namelist():
            if not n.endswith('.json'):continue
            cid=n[:-5]; b=z.read(n)
            topo=re.search(rb'MOFid-v1\.([^."]+)',b)
            topo=topo[1].decode() if topo else '?'
            key=re.search(rb'"hashkey":\s*"([^"]+)"',b)
            m[cid]=[sha(z.read(cid+'.cif')),topo,key[1].decode() if key else None]
            counts[topo]+=1
    print('hMOF',len(m),counts.most_common(40))
    write(O/'hmof_ids.json',m)
if __name__=='__main__':inventory()
