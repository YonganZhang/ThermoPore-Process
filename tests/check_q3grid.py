"""Compare regenerated CH4/N2 input tensors to frozen packed C3 tensors on shared dev IDs."""
from q3data import O,Q,D,C3,sha
import pickle,json,numpy as np
from pathlib import Path
if __name__=='__main__':
    root=D/'extra_benchmarks'/C3/'packed'
    old=json.loads((root/'splits.json').read_bytes())
    index={c:j for j,c in enumerate(old['train']+old['val']+old['test'])}
    pop=json.loads((Q/'cohort.json').read_bytes())
    common=set(pop[C3])&set(pop['ch4n2'])
    candidates=sorted(p for p in (Q/'grid').glob('*.pkl') if p.stem in common)
    assert len(candidates)>=5
    def get(k):return np.load(root/(k+'.npy'),mmap_mode='r')
    z,e,v,grid,nptr,eptr=map(get,['z','edges','vec','grid','npointer','epointer'])
    for p in candidates[:5]:
        b=p.read_bytes();assert sha(b)==p.with_suffix('.sha').read_text()
        j=index[p.stem];a,u=nptr[j:j+2];s,t=eptr[j:j+2]
        old=[z[a:u],e[s:t],v[s:t],grid[j]]
        for name,ref,arr in zip(['z','edges','vec','grid'],old,pickle.loads(b),strict=True):
            np.testing.assert_array_equal(ref,arr,err_msg=p.stem+' '+name)
        print(p.stem,'all input arrays equal')
