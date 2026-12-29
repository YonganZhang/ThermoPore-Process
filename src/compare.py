"""One experiment per cell. Only scheduled after both GPU profiles pass."""
from pilot import *
from lightgbm import LGBMRegressor
from harness import KEY

def score(task,ids,y,pred,seed,run):
    columns=tasks['CO2']['columns'][:5] if task=='A' else tasks[C3]['columns'][:1]
    truth=[];outputs=[]
    for c,hat in zip(ids,pred,strict=True):
        target=decode(y[c] if task=='A' else torch.tensor(y[c]),task)
        for j,name in enumerate(columns):
            key=dict(task=name,seed=seed,sample_id=c)
            truth.append(dict(**key,truth=float(target[j])))
            outputs.append(dict(**key,prediction=float(hat[j])))
    emit(run/'truth.csv',truth);emit(run/'pred.csv',outputs)
    scores=evaluate(read(run/'pred.csv'),read(run/'truth.csv'))
    primary=np.mean([v['value'] for v in scores if task=='B' or float(v['task'].split('_')[-1])<=.1])
    out=dict(primary=float(primary),full=float(np.mean([v['value'] for v in scores])),scores=scores)
    if task=='B':out.update(r2=scores[0]['r2'],tail=scores[0]['worst5_sse_share'])
    write(run/'metrics.json',out)
    print('metrics',run, out)

def tree(task,split,d,y,seed,run):
    tr,val,ev=split
    def feats(ids):return np.stack([d[i][-1] for i in ids])
    result=[]
    for j in range(5 if task=='A' else 1):
        tree=LGBMRegressor(random_state=seed,n_estimators=300,num_leaves=20,learning_rate=.04,n_jobs=4,verbosity=-1)
        tree.fit(feats(tr),[y[i][j] for i in tr])
        tree.booster_.save_model(str(run/f'tree{j}.txt'))
        result.append(tree.predict(feats(ev)))
    z=np.stack(result,1)
    return z if task=='A' else np.exp(z)

def run(task):
    panel=guard(); info=gpu()
    for k in 'AB':
        v=load('profile'+k+'/training.json')
        assert v['speed']>=15 and v['violations']==0 and v['steps']>0
    with open(O/'geometry.pkl','rb') as f:d=pickle.load(f)
    y=targets(panel,task);cache=Packed('CO2' if task=='A' else C3)
    assert set(y)<=set(cache.index)
    cases=[(s,0) for s in cfg['seeds']] if task=='A' else [(7,f) for f in cfg['folds']]
    for seed,fold in cases:
        split=partition(panel,task,fold)
        root=O/'runs'/task/f'{seed}-{fold}'
        for kind in ('lightgbm','pore','direct','spb_multi','spb_single'):
            if (O/'STOP.json').exists():return
            folder=root/kind; folder.mkdir(exist_ok=True,parents=True)
            if (folder/'metrics.json').exists():continue
            if kind=='lightgbm':pr=tree(task,split,d,y,seed,folder)
            elif kind=='spb_single':
                values=[]
                for j in range(5 if task=='A' else 1):
                    if (O/'STOP.json').exists():return
                    target={c:v[j:j+1] for c,v in y.items()}
                    values.append(fit(task,kind,seed,fold,split,d,target,folder/str(j),info,cache=cache))
                    gc.collect()
                pr=np.hstack(values)
            else:pr=fit(task,kind,seed,fold,split,d,y,folder,info,cache=cache if kind=='spb_multi' else None)
            score(task,split[2],y,pr,seed,folder);gc.collect()
            if task=='B' and kind.startswith('spb'):
                fail=0
                for _,f in cases:
                    r=root.parent/f'7-{f}'
                    if not (r/'pore/metrics.json').exists():continue
                    m=json.loads((r/'pore/metrics.json').read_text())
                    others=[json.loads(p.read_text()) for p in r.glob('spb_*/metrics.json')]
                    fail+=int(any(m['primary']>=other['primary'] or m['tail']>=other['tail'] for other in others))
                if fail>=2:
                    write(O/'STOP.json',dict(reason='4/5 joint wins impossible',failed_folds=fail))
                    return
    if task=='A':
        def mean(k):return np.mean([load(f'runs/A/{s}-0/{k}/metrics.json')['primary'] for s,_ in cases])
        if any(mean('pore')>=mean(k) for k in ('spb_single','spb_multi')):
            write(O/'STOP.json',dict(reason='A low pressure mean fails'))
    print('complete',task)
if __name__=='__main__':run(sys.argv[1])
