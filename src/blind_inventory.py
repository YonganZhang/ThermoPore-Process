"""Metadata and structures only. Header pass never parses an outcome."""
import csv,tarfile,zipfile,io
from collections import Counter
from pathlib import Path
from blind_freeze import O,A,Q,H,D,B,X,LOCK,verify,create,jsonfile,digest,now
from harness import read,emit
from q3metrics import C3,CH,partition
from inventory import sha

CROSS=('cof','ppn','zeolite')
def audit():
    verify(LOCK)
    for line in (O/'lock.sha256').read_text().splitlines():
        h,k=line.split('  ');assert verify(O/k)==h
    lock=jsonfile(LOCK)['groups']
    ids=sorted(c for v in lock.values() for c in v)
    meta={r['id']:r for r in read(O/'splits.csv')}
    assert set(ids)=={c for c,r in meta.items() if r['role']=='blind'}
    assert all(meta[c]['group']==g for g,cs in lock.items() for c in cs)
    assert len(ids)==len(set(ids))==277 and len(lock)==236
    hm=[c for c in ids if c.startswith('hMOF-')]
    core=sorted(set(ids)-set(hm));assert (len(hm),len(core))==(12,265)
    def keys(part):return set(part),{meta[c]['group'] for c in part},{h for c in part for h in meta[c]['sha256'].split('|')}
    blind=keys(ids)
    rows=[]
    def check(name,part):
        k=keys(part)
        z=[len(a&b) for a,b in zip(k,blind,strict=True)]
        assert not any(z), (name,z)
        rows.append(dict(pool=name,ids=len(k[0]),families=len(k[1]),hashes=len(k[2]),overlap_id=z[0],overlap_family=z[1],overlap_sha=z[2]))
    check('all_nonblind',set(meta)-set(ids))
    for p in (Q/'cohort.json',Q/'folds.json',A/'coal_4996/split.json'):verify(p)
    pop=jsonfile(Q/'cohort.json')
    for k,v in pop.items():check(k,v)
    for k in ('4996','97862'):
        folder=A/'unified'/('unified_'+k)
        verify(folder/'best.pt')
        assert jsonfile(folder/'fit.json')['split_sha256']==digest(folder/'split.json')
        data=jsonfile(folder/'split.json')['split']
        assert data==(jsonfile(A/'coal_4996/split.json')['split'] if k=='4996' else {i:pop[i] for i in data})
        for key,v in data.items():check(k+'_'+key,v)
    for k,s in jsonfile(Q/'folds.json').items():
        assert set(sum(s,[]))==set(pop[k])
        for f in range(5):
            for part,v in zip(('train','val','test'),partition(s,f),strict=True):check(f'{k}_{f}_{part}',v)
    emit(H/'overlap.csv',rows)
    emit(H/'ids.csv',[meta[c] for c in ids])
    t,h=jsonfile(O/'benchmark_ids.json')
    counts={}
    for k,s in t.items():
        found=set(sum(s.values(),[]))&set(ids)
        assert found=={c for c in ids if k in meta[c]['tables'].split('|')}
        counts[k]={'ids':len(found),'families':len(keys(found)[1]),'rows':sum(c in found for c in sum(s.values(),[]))}
    for part,group in [('hmof',hm),('core',core)]:counts[part+'_domain']={'ids':len(group),'families':len(keys(group)[1])}
    print(counts)
    create(H/'support.json',{'time':now(),'coverage':counts,'scope':'All registered supervised and validation IDs. External foundation pretraining membership unknown.','freeze':digest(H/'frozen.sha256')})
    with zipfile.ZipFile(B/'raw.zip','w') as out:
        for names,archive in ((hm,D/'mofdb.zip'),(core,O/'core.zip')):
            with zipfile.ZipFile(io.BytesIO(archive.read_bytes())) as z:
                for c in names:
                    raw=z.read(c+'.cif')
                    assert sha(raw) in meta[c]['sha256'].split('|')
                    out.writestr(c+'.cif',raw)
    print('raw ready',digest(B/'raw.zip'))
    return t,h

def survey(t,h):
    cols={};selected={}; entries={}
    for k in CROSS:
        ids=sum(t[k].values(),[])
        selected[k]={c.removesuffix('.0') if k=='zeolite' else c for c in ids};entries[k]=set()
    with zipfile.ZipFile(B/'cross.zip','w') as out,tarfile.open(D/'benchmark.tar.gz','r:gz') as tf:
        for member in tf:
            p=Path(member.name)
            if not member.isfile() or len(p.parts)<3 or p.name.startswith('._'):continue
            k=p.parts[1]
            if p.name.startswith('benchmark.') and p.name.endswith('.csv'):
                header=next(csv.reader([tf.extractfile(member).readline().decode('utf-8-sig')]))
                if k not in cols:print(k,header[:32])
                assert cols.setdefault(k,header)==header
                if k in CROSS:out.writestr(k+'/'+p.name,tf.extractfile(member).read())
            if k in CROSS and p.suffix=='.cif' and p.stem in selected[k]:
                raw=tf.extractfile(member).read()
                assert sha(raw)==h[k][p.stem] and p.stem not in entries[k]
                out.writestr(k+'/'+p.name,raw);entries[k].add(p.stem)
    assert selected==entries and set(cols)==set(t)
    create(X/'schema.json',cols)
    create(X/'sources.json',{'archive':digest(D/'benchmark.tar.gz'),'subset':digest(B/'cross.zip')})
    print('ready')
if __name__=='__main__':
    survey(*audit())
