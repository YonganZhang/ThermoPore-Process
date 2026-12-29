"""Periodic atom and void network, all trainable parameters randomly initialized."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

def mlp(d,h,out):
    return nn.Sequential(nn.Linear(d,h),nn.SiLU(),nn.Linear(h,out))
def pack(records,device='cpu'):
    parts=[[] for _ in range(9)];n=c=0
    for b,(z,e,v,ac,u,f,w,r,_) in enumerate(records):
        for col,x in zip(parts,(z,e+n,v,ac+[n,c],u,f,w+c,r,np.full(len(f),b,dtype='i8'))):
            col.append(x)
        n+=len(z);c+=len(f)
    return [torch.as_tensor(np.concatenate(x),device=device) for x in parts]+[len(records)]
def aggregate(x,i,n):
    out=x.new_zeros((n,*x.shape[1:])).index_add_(0,i,x)
    count=x.new_zeros(n).index_add_(0,i,x.new_ones(len(i)))
    return out/count.clamp_min(1).view(n,*([1]*(x.ndim-1)))
def direction(v):
    d=v.norm(dim=1,keepdim=True).clamp_min(1e-7)
    return v/d,torch.exp(-2*(d-torch.linspace(0,8,24,device=v.device))**2)
class Atom(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(256)
        self.src=nn.Linear(256,256)
        self.radial=mlp(24,96,256)
        self.vector=nn.Linear(64,64,bias=False)
        self.mix=mlp(512,896,320)
    def forward(self,x,v,e,unit,rbf):
        i,j=e.T
        y=self.norm(x)
        s,a,b=torch.split(self.src(y)[j]*self.radial(rbf),[128,64,64],1)
        dv=aggregate(unit[:,:,None]*a[:,None,:]+self.vector(v)[j]*b[:,None,:],i,len(x))
        u=v+dv
        inv=torch.cat((u.float().norm(dim=1),(v*dv).sum(1)),1)
        update=self.mix(torch.cat((y,aggregate(s,i,len(x)),inv),1))
        return x+update[:,:256],u*torch.sigmoid(update[:,None,256:])
class Window(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(320)
        self.edge=mlp(2,128,320)
        self.sender=nn.Linear(320,320)
        self.update=mlp(640,1024,320)
    def forward(self,x,e,r):
        i,j=e.T;y=self.norm(x)
        msg=self.sender(y)[j]*torch.sigmoid(self.edge(r))
        return x+self.update(torch.cat((y,aggregate(msg,i,len(x))),-1))

def isotherm(raw,pressure,T=298.0):
    # Each latent site has fixed capacity and positive adsorption heat (kJ/mol).
    with torch.autocast(raw.device.type,enabled=False):
        a,b,h=raw.float().chunk(3,-1)
        a=F.softplus(a)+1e-7
        h=1+65*torch.sigmoid(h-1)
        logb=8*torch.tanh(b/3)-1+h*(1/T-1/298.)/0.008314462618
        b=logb.clamp(-40,40).exp()
        z=b[...,None]*pressure
        q=(a[...,None]*(z/(1+z))).sum(-2)
        k=(a*b).sum(-1)
        # Implicit constant-loading derivative: Qst = weighted site heat.
        weight=(a*b)[...,None]/(1+z).square()
        heat=(weight*h[...,None]).sum(-2)/weight.sum(-2).clamp_min(1e-30)
        return q,k,heat
class PoreCavNet(nn.Module):
    def __init__(self,task='CO2',direct=False):
        super().__init__()
        self.co2=task=='CO2';self.direct=direct
        self.embedding=nn.Embedding(119,256)
        self.atom=nn.ModuleList(Atom() for _ in range(4))
        self.bridge=mlp(256+64+24,384,320)
        self.geometry=mlp(5,128,320)
        self.window=nn.ModuleList(Window() for _ in range(3))
        self.guest=mlp(4,128,320)
        # Molecular mass, carbon, hydrogen, oxygen counts (scaled).
        self.register_buffer('gas',torch.tensor([[.4401,.25,0.,1.]] if self.co2 else [[.441,.75,1.,0.],[.4208,.75,.75,0.]]))
        self.pool=nn.Sequential(nn.LayerNorm(320),mlp(320,512,320))
        self.head=mlp(320,384,12)
        self.register_buffer('pressure',torch.tensor([.01,.05,.1,.5,2.5]))
    def forward(self,batch,physical=False):
        z,e,d,ac,u,f,w,r,b,n=batch
        x=self.embedding(z); v=x.new_zeros(len(x),3,64)
        unit,rbf=direction(d)
        for op in self.atom:x,v=op(x,v,e,unit,rbf)
        i,j=ac.T;unit,rbf=direction(u)
        proj=(v[i]*unit[:,:,None]).sum(1)
        msg=self.bridge(torch.cat([x[i],proj,rbf],1))
        c=self.geometry(f)+aggregate(msg,j,len(f))
        for op in self.window:c=op(c,w,r)
        g=self.guest(self.gas)
        latent=self.pool(c[:,None,:]+g[None,:,:])
        raw=self.head(aggregate(latent,b,n)).float()
        if self.direct:
            return raw[:,0,:10] if self.co2 else torch.stack((raw[:,0,0]-raw[:,1,0],raw[:,0,1],raw[:,1,1]),1)
        if physical:return raw
        q,k,h=isotherm(raw,self.pressure)
        if self.co2:return torch.cat([q[:,0],h[:,0]],1)
        # bar to Pa for the two auxiliary Henry constants.
        lk=k.log()-np.log(1e5)
        return torch.stack([lk[:,0]-lk[:,1],lk[:,0],lk[:,1]],1)
