"""Freeze pilot IDs using structure groups and label availability only."""
from lock import *
import math
from harness import read
def main():
    verify()
    meta={r['id']:r for r in read(O/'splits.csv') if r['role']=='dev'}
    h=load('clean_hmof.json'); tasks=json.loads(Path('configs/tasks.json').read_text())
    candidates=collections.defaultdict(list)
    for c,r in meta.items():
        if 'hmof' in r['tables'].split('|') and c in h and all(math.isfinite(h[c].get(x,math.nan)) for x in tasks['CO2']['columns']):
            candidates[int(r['fold'])].append(c)
    for a in candidates.values():a.sort(key=lambda c:sha(('pilot1'+c).encode()))
    val=candidates[1][:200];ev=sum((candidates[i] for i in [2,3,4]),[])[:200]
    train=candidates[0][:2000-len(val)-len(ev)]
    assert len(train+val+ev)==2000 and min(len(val),len(ev))>=100
    core=[[r['id'] for r in read(O/(C3+'.csv')) if r['id'] in meta and meta[r['id']]['fold']==str(k)] for k in range(5)]
    print('A',list(map(len,(train,val,ev))),'B',list(map(len,core)))
    pilot={'A':[train,val,ev],'B':core}
    for split in pilot.values():
        for a,b in itertools.combinations(split,2):assert not {meta[c]['group'] for c in a}&{meta[c]['group'] for c in b}
    path=O/'pilot.json'
    if path.exists():assert load(path.name)==pilot
    else:write(path,pilot)
    manifest=O/'pilot.sha256'
    files=[path,O/'lock.sha256',O/'clean_hmof.json',O/(C3+'.csv'),Path('configs/pilot.json'),Path('configs/tasks.json')]
    data=''.join(sha(p.read_bytes())+'  '+str(p)+'\n' for p in files)
    if manifest.exists():assert manifest.read_text()==data
    else:manifest.write_text(data)
if __name__=='__main__':main()
