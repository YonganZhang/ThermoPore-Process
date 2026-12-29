"""Frozen upstream modules, local lifecycle and packed gathers. No upstream writes."""
from types import SimpleNamespace
import torch
from torch import nn
from inventory import D,O
import numpy as np
import json,os
from pathlib import Path

class Packed:
    def __init__(self,task):
        folder={'CO2':'hmof','N2':'hmof'}.get(task,task)
        root=D if folder=='hmof' else D/'extra_benchmarks'/folder/'packed'
        s=json.loads(((Path(os.environ['R'])/'data' if root==D else root)/'splits.json').read_text())
        self.index={n:i for i,n in enumerate(s['train']+s['val']+s['test'])}
        for k in ['grid','npointer','epointer','z','edges','vec']:
            setattr(self,k,np.load(root/(k+'.npy'),mmap_mode='r'))
        self.count=np.diff(self.npointer)
    def batch(self,ids,device):
        idx=[self.index[i] for i in ids]
        n=self.count[idx];start=np.cumsum(n)-n
        gather=np.zeros((len(idx),max(n)),dtype=np.int64)
        mask=np.arange(max(n))[None,:]>=n[:,None]
        gather[~mask]=np.arange(n.sum())
        zs=[]; edges=[];v=[]
        for i,s in zip(idx,start):
            a,b=self.npointer[i:i+2];u,w=self.epointer[i:i+2]
            zs.append(self.z[a:b]); edges.append(self.edges[u:w]+s);v.append(self.vec[u:w])
        return tuple(torch.as_tensor(x,device=device) for x in [np.concatenate(zs),np.concatenate(edges).T.copy(),np.concatenate(v),mask,gather,self.grid[idx]])
class Spb(nn.Module):
    def __init__(self,outputs=1,keep=True):
        super().__init__()
        from spbnet.modules.gnn.painn import PaiNN
        from spbnet.modules.vit3d import ViT3D
        self.model=m=nn.Module()
        m.painn=PaiNN(n_atom_basis=128,n_interactions=6,cutoff=10.,epsilon=1e-8,shared_interactions=False,shared_filters=False)
        m.pes_encoder=ViT3D(24,3,36,512,8,2048,.15)
        m.cls_emb=nn.Parameter(torch.randn(512));m.default_vn_mem=nn.Parameter(torch.randn(512))
        m.struc_proj=nn.Sequential(nn.Linear(128,512))
        self.pooler=nn.Sequential(nn.Linear(512,512),nn.Tanh())
        self.head=nn.Sequential(nn.Linear(512,outputs))
        state=torch.load(D/'tensors.pt',map_location='cpu',mmap=True,weights_only=True)['state_dict']
        missing,extra=self.load_state_dict(state,strict=False)
        assert set(missing)=={'head.0.weight','head.0.bias'} and len(extra)==26,(missing,extra)
        if not keep:self.pooler[0].reset_parameters()
        self.head[0].reset_parameters()
    def forward(self,batch):
        z,e,v,mask,gather,grid=batch
        h,_=self.model.painn(SimpleNamespace(atomic_numbers=z.long(),edge_index=e.long(),edge_vec=v))
        mem=self.model.struc_proj(h)[gather].masked_fill(mask[...,None],0.)
        cls,_=self.model.pes_encoder(grid,memory=mem,memory_key_padding_mask=mask)
        return self.head(self.pooler(cls)).float()
if __name__=='__main__':
    torch.set_num_threads(4)
    m=Spb().eval()
    print('parameters',sum(p.numel() for p in m.parameters()))
    for task in ('heat','c3h6c3h8coremof','N2'):
        p=Packed(task)
        from harness import read
        ids=[r['id'] for r in read(O/'splits.csv') if r['role']=='dev' and r['id'] in p.index][:1]
        with torch.no_grad():print(task,ids,m(p.batch(ids,'cpu')))
