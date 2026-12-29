from inventory import *
from lock import verify,load
from harness import read
import itertools
def main():
    lock=verify()
    rows=read(O/'splits.csv')
    m={r['id']:r for r in rows}
    assert len(rows)==len(m)
    t,_=load('benchmark_ids.json')
    assert all(m[c]['role']=='retrospective_public_only' for v in t.values() for c in v['test'])
    for field in ['id','group','sha256']:
        seen={}
        for r in rows:
            for k in r[field].split('|'):assert seen.setdefault(k,r['fold'])==r['fold']
        print(field,len(seen),'cross-fold 0')
    h=load('clean_hmof.json'); q=read(O/'quarantine.csv')
    raw=load('hmof_ids.json')
    for i in (0,2):assert len({raw[c][i] for c in h})==len(h)
    assert not set(h)&{r['id'] for r in q}
    print('quarantined',len(q),len({r['id'] for r in q}))
    blind={c for cs in lock['groups'].values() for c in cs}
    assert not set(h)&blind
    for name in [C3,'hmof','heat','coremof','ch4n2','tsd']:
        assert not {r['id'] for r in read(O/(name+'.csv'))}&blind
    panel=load('pilot.json')
    for section in panel.values():
        assert all(m[c]['role']=='dev' for c in sum(section,[]))
        for a,b in itertools.combinations(section,2):
            assert not {m[c]['group'] for c in a}&{m[c]['group'] for c in b}
    print('blind exclusions',len(blind),'PASS')
if __name__=='__main__':main()
