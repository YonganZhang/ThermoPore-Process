"""Assign a single split across all tasks, without inspecting target values."""
from inventory import *
import itertools
LOCK=O/'locked_blind_families.json'
MAN=O/'lock.sha256'
def load(name):return json.loads((O/name).read_bytes())
def verify():
    files={}
    for line in MAN.read_text().splitlines():
        h,n=line.split('  ')
        assert sha((O/n).read_bytes())==h,n
        files[n]=h
    assert {LOCK.name,'splits.csv','benchmark_ids.json','hmof_ids.json','core_wl.json'}==set(files)
    return load(LOCK.name)
def link(parent,keys,cid,tag):
    def root(c):
        while parent[c]!=c:
            parent[c]=parent[parent[c]]
            c=parent[c]
        return c
    v=root(keys.setdefault(tag,cid)); u=root(cid)
    parent[max(u,v)]=min(u,v)
def main():
    if MAN.exists():verify();return
    t,f=load('benchmark_ids.json')
    hm=load('hmof_ids.json'); wl=load('core_wl.json')
    hist=set(); tables=collections.defaultdict(set); hashes=collections.defaultdict(set)
    for name,s in t.items():
        for fold,ids in s.items():
            for cid in ids:
                tables[cid].add(name)
                hashes[cid].add(f[name][cid.removesuffix('.0') if name=='zeolite' else cid])
                if fold=='test':hist.add(cid)
    alias={}; parent={c:c for c in sorted(set(tables)|set(hm))}
    bad=set()
    for cid in parent:
        if cid in hm:
            h,net,key=hm[cid];hashes[cid].add(h)
            if key:link(parent,alias,cid,('mofdb',key))
            if re.fullmatch('[a-z]{3,4}',net):link(parent,alias,cid,('net',net))
            else:bad.add(cid)
        elif cid in wl:
            key,err=wl[cid]
            if key:link(parent,alias,cid,('wl',key))
            else:bad.add(cid)
            m=re.match(r'^([A-Z]{6})\d*(?:_|$)',cid)
            if m:link(parent,alias,cid,('ref',m[1]))
        for h in hashes[cid]:link(parent,alias,cid,('sha',h))
    groups=collections.defaultdict(list)
    for cid in parent:
        p=cid
        while p!=parent[p]:p=parent[p]
        groups[p].append(cid)
    folds={}; locks={}; counts={}; methane_seen=set(t['ch4n2']['train'])
    for name,pool,priority in [('hmof',set(hm),set(hm)),('core',set(wl)&tables.keys(),set(sum(t[C3].values(),[]))),('other',set(parent),set(parent))]:
        eligible={g:[i for i in ids if i in pool and i not in hist and i not in bad] for g,ids in groups.items() if g not in folds}
        eligible={g:ids for g,ids in eligible.items() if ids}
        sizes={g:sum(c in priority for c in ids) for g,ids in eligible.items()}
        cap=int(len(pool)*.025)
        tally=[0]*5; overall=[0]*5; used=0
        if name!='other':
            for g in sorted(eligible,key=lambda g:sha(('blind-v1'+g).encode())):
                # Earlier public C3 and hMOF rows have already been examined.
                # Reserve only families with no such history (nor exposed methane train).
                if any(i in hist or tables[i]&{'hmof','hmofheat',C3,'heat'} or i in methane_seen for i in groups[g]):continue
                if any(i in bad for i in groups[g]):continue
                if 0<len(eligible[g])<=cap-used:
                    folds[g]='blind';locks[g]=groups[g];used+=len(eligible[g])
        for g in sorted(eligible,key=lambda g:(-sizes[g],-len(eligible[g]),g)):
            if g in folds:continue
            k=min(range(5),key=lambda k:(tally[k],overall[k],k))
            tally[k]+=sizes[g];overall[k]+=len(eligible[g]);folds[g]=str(k)
        counts[name]=dict(primary=tally,all=overall,blind_size=used)
    print(counts,'unknown topology',len(bad))
    with (O/'splits.csv').open('w') as out:
        w=csv.writer(out); w.writerow(['id','group','fold','role','tables','sha256'])
        for g,ids in groups.items():
            fold=folds.get(g,'audit')
            for c in ids:
                role=('blind' if fold=='blind' else 'retrospective_public_only' if c in hist else 'unresolved_audit_only' if c in bad else 'dev')
                w.writerow([c,g,fold,role,'|'.join(sorted(tables[c])),'|'.join(sorted(hashes[c]))])
    write(LOCK,dict(policy='v1: transitive SHA + MOFdb hashkey + MOFid net / CoRE refcode and H-free degree-WL4 bond graph proxy',groups=locks,counts=counts))
    MAN.write_text(''.join(sha((O/n).read_bytes())+'  '+n+'\n' for n in [LOCK.name,'splits.csv','benchmark_ids.json','hmof_ids.json','core_wl.json']))
    verify()
if __name__=='__main__':main()
