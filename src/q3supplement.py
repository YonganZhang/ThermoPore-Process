"""Finish the two requested CoRE references at Seed 1, even on a negative tree gate."""
from q3train import gpu,cohort,group_folds,load_graphs,Q,C3,CH,partition,targets,gate,write,json
from q3spb import Packed,Grid,compare_model
from q3metrics import aggregate
import sys
def main(task):
    assert task in (C3,CH)
    assert (Q/'gate_lightgbm.json').is_file()
    meta,pop=cohort();folds=group_folds(meta,pop)
    assert folds==json.loads((Q/'folds.json').read_bytes()) and pop==json.loads((Q/'cohort.json').read_bytes())
    data=load_graphs('core',pop)
    cache=Packed(C3) if task==C3 else Grid(CH,pop[CH])
    if task==C3:assert set(pop[task])<=cache.index.keys()
    target=targets(task,pop[task])
    write(Q/f'gpu_compare_{task}.json',gpu())
    for kind in ('spb_multi','spb_single'):
        for i in range(5):
            folder=Q/'runs'/task/str(i)/kind
            if not (folder/'pred.csv').is_file():
                if folder.exists() and list(folder.iterdir()):
                    raise RuntimeError(f'partial fold, check before resuming {folder}')
                compare_model(task,kind,i,partition(folds[task],i),data,target,cache)
        aggregate(task,kind,folds[task],target)
        if task==CH:gate(folds,meta,pop,kind)
if __name__=='__main__':main(sys.argv[1])
