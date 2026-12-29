"""Seed 1 comparators. A missing PES index is a hard block, never a subset fallback."""
import torch,json,pickle,gc
import numpy as np
from q3metrics import CH,C3,columns,targets,partition,record,tree,compare
from q3data import Q,sha,write
from baseline import Packed
from harness import emit
class Grid:
    def __init__(self,task,ids):
        path=Q/'grid'/(task+'.json')
        if not path.is_file():raise RuntimeError('incomplete official PES cache: '+task)
        self.hashes=json.loads(path.read_bytes())
        if set(ids)!=set(self.hashes) or not all(isinstance(h,str) for h in self.hashes.values()):raise ValueError(task)
    def load(self,c):
        buf=(Q/'grid'/(c+'.pkl')).read_bytes()
        if sha(buf)!=self.hashes[c]:raise ValueError(c)
        return pickle.loads(buf)
    def batch(self,ids,device):
        z,e,v,grid=zip(*(self.load(c) for c in ids))
        n=np.asarray(list(map(len,z)));s=np.cumsum(n)-n
        mask=np.arange(max(n))[None,:]>=n[:,None]
        gather=np.zeros_like(mask,dtype=np.int64);gather[~mask]=np.arange(n.sum())
        edges=np.concatenate([edge+k for edge,k in zip(e,s,strict=True)]).T.copy()
        return tuple(torch.as_tensor(x,device=device) for x in [np.concatenate(z),edges,np.concatenate(v),mask,gather,np.stack(grid)])
def compare_model(task,kind,fold,split,d,t,cache):
    from q3train import fit
    folder=Q/'runs'/task/str(fold)/kind;folder.mkdir(parents=True,exist_ok=True)
    if kind=='spb_single':
        values=[]
        for j in range(len(columns(task))):
            target={c:v[j:j+1] for c,v in t.items()}
            values.append(fit(task,kind,d,target,split,folder/str(j),cache));gc.collect()
        z=np.hstack(values)
    elif kind=='lightgbm':z=tree(task,split,d,t,folder)
    else:z=fit(task,kind,d,t,split,folder,cache)
    record(task,kind,fold,split[2],t,z,folder);gc.collect()
def remaining(d,meta,pop,folds):
    from q3train import gate,load_graphs
    for kind in ('spb_multi','spb_single'):
        for task in (C3,CH):
            t=targets(task,pop[task])
            cache=Packed(C3) if task==C3 else Grid(CH,pop[task])
            for f in range(5):compare_model(task,kind,f,partition(folds[task],f),d,t,cache)
        if not gate(folds,meta,pop,kind):return
    task='independent';split=tuple(pop[k] for k in ('independent','val','test'))
    ids=sum(split,[]);t=targets(task,ids)
    d=load_graphs('full',pop)
    for kind in ('lightgbm','pore','spb_multi','spb_single'):
        cache=Grid(task,ids) if kind.startswith('spb') else None
        compare_model(task,kind,0,split,d,t,cache)
        if kind!='lightgbm':
            result=compare(task,[split[2]],t,'lightgbm' if kind=='pore' else kind)
            emit(Q/('hmof_vs_'+result[0]['comparator']+'.csv'),result)
            if not all(r['won'] for r in result):
                write(Q/'seed1.json',dict(status='STOP',metrics=result));return
    write(Q/'seed1.json',dict(status='PASS',seed=1))
