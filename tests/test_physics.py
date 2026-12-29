from pore import *
from lock import verify,load,O
from geometry import winding
import pickle
verify()
torch.set_num_threads(3)
p=load('pilot.json')
with open(O/'geometry.pkl','rb') as f:d=pickle.load(f)
torch.manual_seed(7)
for name,task in [('A','CO2'),('B','C3')]:
    ids=p[name][0][:2]
    batch=pack([d[c] for c in ids])
    m=PoreCavNet(task).eval()
    n=sum(t.numel() for t in m.parameters())
    assert 5e6<=n<=9e6
    with torch.no_grad():
        y=m(batch); raw=m(batch,True)
        rot=torch.linalg.qr(torch.randn(3,3)).Q
        batch[2]=batch[2]@rot;batch[4]=batch[4]@rot
        torch.testing.assert_close(m(batch),y,atol=1e-5,rtol=1e-5)
        pres=torch.tensor([0.,1e-7,.1,.5,1.,10.])
        q,k,h=isotherm(raw,pres)
        assert (q[...,0]==0).all() and (q.diff()>=0).all()
        torch.testing.assert_close(q[...,1]/1e-7,k,rtol=2e-5,atol=1e-6)
        if name=='B':torch.testing.assert_close(y[:,0],(k[:,0]/k[:,1]).log(),atol=2e-6,rtol=2e-6)
        print(task,n,'PASS rotation, zero, monotonicity, Henry')
    t=torch.tensor(298.,requires_grad=True); pp=torch.tensor([.1],requires_grad=True)
    q,k,h=isotherm(raw,pp,t)
    dt,dp=torch.autograd.grad(q[0,0,0],(t,pp))
    torch.testing.assert_close((-dt*.008314462618*t**2/(dp*pp))[0],h[0,0,0])
assert winding(1,np.array([[0,0]]),np.array([[1,0,0]]),np.array([2.]))==2
print('PASS analytic derivative and periodic winding')
