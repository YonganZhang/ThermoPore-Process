"""Independent offline audit for available Q3 outputs. Never requests Q3.3 inputs."""
from q3data import Q,sha,O,C3,SPLIT,write
import json,csv,math,collections,statistics
def load(p):return json.loads(p.read_bytes())
def cohort_check():
    meta={}
    assert sha((O/'splits.csv').read_bytes())==SPLIT
    for r in csv.DictReader((O/'splits.csv').open()):
        if r['role']!='blind':meta[r['id']]=r
    pop=load(Q/'cohort.json')
    splits=load(Q/'folds.json')
    lookup={}
    for task,sets in splits.items():
        assert len(sets)==5 and sorted(sum(sets,[]))==pop[task]
        for f,group in enumerate(sets):
            for c in group:
                r=meta[c]
                assert r['role']=='dev'
                for k in [c,r['group']]+r['sha256'].split('|'):
                    assert lookup.setdefault(k,f)==f
    for label in ['independent','val','test']:
        for c in pop[label]:
            r=meta[c]
            assert r['role']=='dev'
            for k in [c,r['group']]+r['sha256'].split('|'):
                assert lookup.setdefault(k,label)==label
    index=load(Q/'index.json')
    assert sha((Q/'cohort.json').read_bytes())==index['cohort']
    for kind in ('core','full'):
        names=[s for s in index['shards'] if s['file'].startswith(kind+'-')]
        assert len(set(s['file'] for s in names))==len(names)
        assert sum(s['n'] for s in names)==len(set(pop[kind]))==len(pop[kind])
    assert pop['full']==sorted(json.loads((O/'clean_hmof.json').read_bytes()))
    return splits
def score(task,folds,kind):
    root=Q/'runs'/task
    truth={row['id']:row for row in csv.DictReader((O/(task+'.csv')).open())}
    names=['S_inf'] if task==C3 else [f'{g}_loading_{p}' for g in ('CH4','N2') for p in (0.1,1,10)]
    records=collections.defaultdict(list)
    for f,ids in enumerate(folds):
        expected={}
        for c in ids:
            for key,idx in zip(names,([6] if task==C3 else range(6)),strict=True):
                y=float(truth[c][str(idx)])
                if math.isfinite(y):expected[key,c]=y
        for r in csv.DictReader((root/str(f)/kind/'pred.csv').open()):
            assert int(r['fold'])==f and r['kind']==kind and int(r['seed'])==1
            actual=expected.pop((r['task'],r['sample_id']))
            assert math.isclose(actual,float(r['truth']),rel_tol=1e-6,abs_tol=1e-8)
            records[r['task']].append((float(r['truth']),float(r['prediction'])))
        assert not expected
    output=load(root/(kind+'.json'));assert set(output)==set(names)
    for key,pairs in records.items():
        y,z=zip(*pairs);e=sorted(abs(v-w) for v,w in pairs)
        cutoff=statistics.quantiles(e,n=100,method='inclusive')[94]
        sse=sum(x*x for x in e)
        row=dict(n=len(y),mae=statistics.mean(e),top5_sse=sum(x*x for x in e[-5:]),
                 r2=1-sse/(statistics.pvariance(y)*len(y)),p95_abs=cutoff,
                 p95_rmse=math.sqrt(statistics.mean(x*x for x in e if x>=cutoff)))
        for k,v in row.items():assert math.isclose(v,output[key][k],abs_tol=1.e-9,rel_tol=1.e-8),(key,k,v,output[key][k])
    return sum(map(len,records.values()))
if __name__=='__main__':
    folds=cohort_check()
    report={'lightgbm':{task:score(task,part,'lightgbm') for task,part in folds.items()}}
    for kind in ('pore','spb_multi','spb_single'):
        if all((Q/'runs'/k/(kind+'.json')).exists() for k in folds):
            report[kind]={task:score(task,part,kind) for task,part in folds.items()}
    print('Verified prediction counts',report)
    write(Q/'independent_audit.json',report)
