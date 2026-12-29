"""Explicit family-excluded hMOF seed-1 replica. No full-run checkpoint import."""
from q3train import fit,load_graphs,gpu,Q,write,cohort,targets,record,CH,C3,sha,json,CFG
from q3metrics import tree,compare,aggregate
from harness import emit
import torch,os
if __name__=='__main__':
    info=gpu()
    # Separate, smaller hard limit while seed 1 is active.
    free,total=torch.cuda.mem_get_info()
    cap=min(info['limit_bytes'],12*2**30)
    torch.cuda.set_per_process_memory_fraction(cap/total)
    info['limit_bytes']=cap
    task='independent'
    meta,pop=cohort()
    assert pop==json.loads((Q/'cohort.json').read_bytes())
    split=tuple(pop[k] for k in [task,'val','test'])
    assert list(map(len,split))==[97862,200,200]
    groups=[{meta[c]['group'] for c in ids} for ids in split]
    assert sum(map(len,groups))==len(set.union(*groups))
    root=Q/'runs'/task
    assert not (root/'0/pore/best.pt').exists()
    root.mkdir(exist_ok=True,parents=True)
    write(root/'support.json',dict(info=info,counts=list(map(len,split)),groups=list(map(len,groups)),seed=1,source='fresh initialization; nonblind family-excluded development holdout'))
    ids=sum(split,[]);allowed=set(ids)
    from q3data import graphs
    d={}
    for shard in graphs('full'):d.update({c:v for c,v in shard.items() if c in allowed})
    assert set(d)==allowed
    t=targets(task,ids)
    for kind in ('pore','lightgbm'):
        folder=root/'0'/kind;folder.mkdir(parents=True,exist_ok=True)
        z=fit(task,kind,d,t,split,folder) if kind=='pore' else tree(task,split,d,t,folder)
        record(task,kind,0,split[2],t,z,folder)
        aggregate(task,kind,[split[2]],t)
    scores=compare(task,[split[2]],t,'lightgbm')
    emit(Q/'hmof_vs_lightgbm.csv',scores)
    print('independent',scores)
