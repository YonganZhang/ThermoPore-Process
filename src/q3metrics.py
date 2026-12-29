"""Seed-1 grouped OOF partitions and strict physical-scale comparisons."""
from q3data import Q,O,C3,sha,write,permitted,labels
from pathlib import Path
import numpy as np, math, csv, json, collections
from harness import emit,read
CFG=json.loads(Path('configs/q3.json').read_bytes())
GASES=CFG['pressure_bar']
COLS=[f'{g}_{kind}_{p:g}' for kind in ['q','heat'] for g,ps in GASES.items() for p in ps]
CH='ch4n2'
def columns(task):
    if task==C3:return ['S_inf']
    if task==CH:return [f'{g}_loading_{p}' for g in ('CH4','N2') for p in (0.1,1,10)]
    return COLS[:14]
def group_folds(meta,pop):
    c3=set(pop[C3]);ch=set(pop[CH])
    fam=collections.defaultdict(list)
    for c in pop['core']:
        assert meta[c]['role']=='dev'
        fam[meta[c]['group']].append(c)
    fixed={meta[c]['group']:int(meta[c]['fold']) for c in c3}
    counts=[0]*5
    for g,f in fixed.items():counts[f]+=len(ch.intersection(fam[g]))
    for g in sorted(fam.keys()-fixed.keys(),key=lambda g:(-len(fam[g]),g)):
        f=counts.index(min(counts));fixed[g]=f;counts[f]+=len(fam[g])
    folds={task:[[c for c in pop[task] if fixed[meta[c]['group']]==f] for f in range(5)] for task in [C3,CH]}
    byhash={}
    for task,sets in folds.items():
        assert sorted(sum(sets,[]))==pop[task]
        for f,ids in enumerate(sets):
            for c in ids:
                assert task!=C3 or int(meta[c]['fold'])==f
                for h in meta[c]['sha256'].split('|'):assert byhash.setdefault(h,f)==f
    return folds
def targets(task,ids):
    if task in (C3,CH):
        idx=[6,4,5] if task==C3 else range(6)
        d={r['id']:np.array([float(r[str(i)]) for i in idx],dtype=np.float32) for r in read(O/(task+'.csv'))}
        if task==C3:
            assert all(d[c][0]>0 for c in ids)
            return {c:np.log(d[c]) for c in ids}
        return {c:d[c] for c in ids}
    data=labels()
    return {c:np.array([data[c].get(k,np.nan) for k in COLS],dtype=np.float32) for c in ids}
def metrics(y,z):
    y=np.array(y,dtype=float);z=np.array(z,dtype=float)
    if y.shape!=z.shape or y.ndim!=1 or not len(y) or not np.isfinite(y+z).all():raise ValueError('invalid join')
    e=np.abs(y-z);threshold=np.quantile(e,.95);sst=np.sum((y-y.mean())**2)
    if sst<=0:raise ValueError('undefined R2')
    return dict(n=len(e),mae=float(e.mean()),r2=float(1-np.sum(e**2)/sst),top5_sse=float(np.sort(e)[-5:]@np.sort(e)[-5:]),
                p95_rmse=float(np.sqrt(np.mean(e[e>=threshold]**2))),p95_abs=float(threshold))
def record(task,kind,fold,ids,t,z,run):
    names=columns(task)
    assert z.shape==(len(ids),len(names)) and len(ids)==len(set(ids)) and np.isfinite(z).all()
    rows=[]
    for c,hat in zip(ids,z,strict=True):
        for j,key in enumerate(names):
            y=float(t[c][j])
            if math.isfinite(y):
                rows.append(dict(task=key,seed=1,sample_id=c,fold=fold,kind=kind,truth=math.exp(y) if task==C3 else y,prediction=float(hat[j])))
    emit(run/'pred.csv',rows)
def aggregate(task,kind,folds,t):
    names=columns(task);rows={}
    for f,ids in enumerate(folds):
        path=Q/'runs'/task/str(f)/kind/'pred.csv'
        expected={(key,1,c) for c in ids for j,key in enumerate(names) if np.isfinite(t[c][j])}
        for r in read(path):
            k=r['task'],int(r['seed']),r['sample_id']
            if k in rows or k not in expected or int(r['fold'])!=f or r['kind']!=kind:raise ValueError(k)
            expected.remove(k);y=float(t[k[2]][names.index(k[0])])
            if task==C3:y=math.exp(y)
            if not math.isclose(float(r['truth']),y,rel_tol=1e-8,abs_tol=1e-8):raise ValueError(k)
            rows[k]=(y,float(r['prediction']))
        if expected:raise ValueError(len(expected))
    result={name:metrics(*zip(*(v for k,v in rows.items() if k[0]==name))) for name in names}
    write(Q/'runs'/task/(kind+'.json'),result)
    return result
def compare(task,folds,t,other):
    a=aggregate(task,'pore',folds,t); b=aggregate(task,other,folds,t)
    scores=[]
    for g in (['S'] if task==C3 else ['CH4','N2'] if task==CH else list(GASES)):
        for metric in ('mae','r2','top5_sse','p95_rmse'):
            x,y=[float(np.mean([v[metric] for key,v in res.items() if key.startswith(g+'_')])) for res in (a,b)]
            scores.append(dict(task=task,gas=g,metric=metric,pore=x,comparator=other,baseline=y,won=x>y if metric=='r2' else x<y))
    return scores
def tree(task,split,d,t,run):
    from lightgbm import LGBMRegressor
    tr,_,ev=split
    def features(ids):return np.stack([d[c][-1] for c in ids])
    x=features(tr);test=features(ev);result=[]
    for j in range(len(columns(task))):
        y=np.array([t[c][j] for c in tr]);keep=np.isfinite(y)
        model=LGBMRegressor(random_state=1,n_estimators=300,num_leaves=20,learning_rate=.04,n_jobs=3,verbosity=-1)
        model.fit(x[keep],y[keep]);result.append(model.booster_.predict(test,num_threads=3))
        model.booster_.save_model(str(run/f'tree{j}.txt'))
    z=np.stack(result,1)
    return np.exp(z) if task==C3 else z
def partition(folds,f):
    v=(f+1)%5
    return sum([ids for j,ids in enumerate(folds) if j not in (f,v)],[]),folds[v],folds[f]
if __name__=='__main__':
    import pickle
    pop=json.loads((Q/'cohort.json').read_bytes())
    folds=group_folds(permitted(),pop)
    write(Q/'folds.json',folds)
    d={}
    for p in sorted((Q/'graphs').glob('core-*.pkl')):
        b=p.read_bytes();assert sha(b)==json.loads(p.with_suffix('.json').read_bytes())['sha256']
        d.update({k:(v[-1],) for k,v in pickle.loads(b).items()})
    assert set(d)==set(pop['core'])
    for task in (C3,CH):
        t=targets(task,pop[task])
        for f in range(5):
            run=Q/'runs'/task/str(f)/'lightgbm';run.mkdir(parents=True,exist_ok=True)
            split=partition(folds[task],f)
            z=tree(task,split,d,t,run);record(task,'lightgbm',f,split[2],t,z,run)
        print(task,list(map(len,folds[task])),aggregate(task,'lightgbm',folds[task],t))
