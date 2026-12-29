"""77 K, six positive noncompetitive sites. Input order follows the frozen encoder."""
import torch
from torch import nn
from torch.nn import functional as F

class Hydrogen(nn.Module):
    def __init__(self, nin=299):
        super().__init__()
        self.register_buffer('mu',torch.zeros(nin))
        self.register_buffer('sd',torch.ones(nin))
        self.body=nn.Sequential(nn.Linear(nin,192),nn.SiLU(),nn.Dropout(.05),
                                nn.Linear(192,128),nn.SiLU(),nn.Linear(128,12))

    def sites(self,x):
        z=self.body(((x-self.mu)/self.sd).clamp(-6,6))
        a,b=z.chunk(2,dim=-1)
        return 10.*F.softplus(a+.65)+1e-7, (b-2.5+torch.linspace(-2,2,6,device=x.device)).clamp(-16,12).exp()

    def forward(self,x,p):
        a,b=self.sites(x)
        return (a[:,:,None]*torch.sigmoid(b.log()[:,:,None]+p.log())).sum(1)
