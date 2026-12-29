"""Grouped validation only. No test loader or full-pretraining entry point."""
import json,os,pickle,sys,time,random,subprocess,math,gc
from pathlib import Path
from inventory import O,sha,write,C3
from lock import verify,load
from harness import read,emit,evaluate,save,restore
from pore import PoreCavNet,pack,isotherm
import numpy as np
import torch
from torch.utils.data import DataLoader
import lightning as L
from baseline import Packed,Spb

cfg=json.loads(Path('configs/pilot.json').read_text())
tasks=json.loads(Path('configs/tasks.json').read_text())
def guard():
    verify()
    for line in (O/'pilot.sha256').read_text().splitlines():
        h,n=line.split('  ')
        if sha(Path(n).read_bytes())!=h:raise RuntimeError('manifest drift '+n)
    ids=load('pilot.json')
    allowed={r['id'] for r in read(O/'splits.csv') if r['role']=='dev'}
    assert set(sum(ids['A']+ids['B'],[]))<=allowed
    return ids
def gpu():
    gpu_id=int(os.environ['CUDA_VISIBLE_DEVICES'])
    text=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.free,power.draw,power.limit','--format=csv,noheader,nounits'],text=True,timeout=15)
    print(text)
    row=next(r.split(', ') for r in text.splitlines() if int(r.split(',')[0])==gpu_id)
    assert float(row[3])/float(row[4])<.9 and torch.cuda.is_available() and 'A800' in torch.cuda.get_device_name()
    free,total=torch.cuda.mem_get_info()
    cap=min(int(row[2])*2**20*2//3,free*2//3,36*2**30)
    torch.cuda.set_per_process_memory_fraction(cap/total)
    torch.set_num_threads(2)
    return dict(gpu=gpu_id,name=torch.cuda.get_device_name(),bytes_total=total,limit=cap,torch=str(torch.__version__),lightning=L.__version__)
def targets(panel,task):
    if task=='A':
        h=load('clean_hmof.json')
        return {i:np.array([h[i][k] for k in tasks['CO2']['columns']],dtype='f4') for i in sum(panel[task],[])}
    a={r['id']:np.array([float(r[str(j)]) for j in tasks[C3]['indices'][:3]],dtype='f4') for r in read(O/(C3+'.csv'))}
    return {i:np.log(a[i]) for i in sum(panel[task],[])}
def partition(panel,task,f):
    if task=='A':return panel['A']
    folds=panel['B']; v=(f+1)%5
    return sum([p for j,p in enumerate(folds) if j not in [f,v]],[]),folds[v],folds[f]
def batches(ids,data,seed=None):
    a=list(ids)
    if seed is not None:random.Random(seed).shuffle(a)
    buf=[];n=0
    for cid in a:
        size=len(data[cid][0])
        if buf and (n+size>cfg['atom_budget'] or len(buf)>=cfg['max_batch']):
            yield buf;buf=[];n=0
        buf.append(cid);n+=size
    if buf:yield buf
class Data(L.LightningDataModule):
    def __init__(self,d,t,split,seed,cache=None):
        super().__init__();self.d=d;self.t=t;self.split=split;self.seed=seed;self.cache=cache
    def get(self,b):
        x=pack([self.d[i] for i in b]) if self.cache is None else self.cache.batch(b,'cpu')
        return x,torch.from_numpy(np.stack([self.t[i] for i in b]))
    def loader(self,j):
        return DataLoader(list(batches(self.split[j],self.d,self.seed if j==0 else None)),batch_size=None,collate_fn=self.get,shuffle=j==0,num_workers=0)
    def train_dataloader(self):return self.loader(0)
    def val_dataloader(self):return self.loader(1)
def decode(y,task):
    return y if task=='A' else y.exp()
class Module(L.LightningModule):
    def __init__(self,net,kind,task,train,run):
        super().__init__();self.net=net;self.kind=kind;self.task=task;self.run=run
        self.register_buffer('mu',torch.tensor(np.nanmean(train,axis=0)))
        self.register_buffer('std',torch.tensor(np.nanstd(train,axis=0)).clamp_min(1e-6))
        self.best=float('inf');self.curve=[]
    def forward(self,x):
        out=self.net(x)
        return out if self.kind=='pore' else out*self.std+self.mu
    def training_step(self,batch,batch_idx):
        x,y=batch
        if batch_idx==3:
            torch.cuda.synchronize();self.start=time.perf_counter();self.count=0
        if batch_idx>=3:self.count+=len(y)
        z=self(x);valid=y.isfinite()
        loss=((z-y.nan_to_num())/self.std).square().masked_fill(~valid,0)
        return loss.sum()/valid.sum().clamp_min(1)
    def on_validation_epoch_start(self):
        torch.cuda.synchronize();self.rate=self.count/(time.perf_counter()-self.start);self.errors=[]
    def validation_step(self,batch,batch_idx):
        x,y=batch;dim=3 if self.task=='A' else 1
        self.errors.append((decode(self(x),self.task)-decode(y,self.task)).abs()[:,:dim])
    def on_validation_epoch_end(self):
        value=float(torch.cat(self.errors).mean())
        assert math.isfinite(value)
        self.curve.append([self.current_epoch,value,self.rate])
        print(self.run.name,'epoch, validation MAE, speed',self.curve[-1])
        if value<self.best:
            self.best=value
            save(self.run,dict(state=self.net.state_dict(),epoch=self.current_epoch,mu=self.mu,std=self.std,val=value))
    def configure_optimizers(self):
        groups=[[],[]]
        for n,p in self.net.named_parameters():groups[int(p.ndim<2 or 'norm' in n)].append(p)
        return torch.optim.AdamW([{'params':groups[0],'weight_decay':.01},{'params':groups[1],'weight_decay':0.}],lr=1e-5 if self.kind.startswith('spb') else 2e-4,foreach=True)

def physical(raw,task):
    p=torch.tensor([0.,1.e-7,.01,.05,.1,.5,2.5,10.],device=raw.device)
    q,k,h=isotherm(raw,p)
    fail=(q[...,0]!=0)|(q.diff() < -1e-6).any(-1)|~torch.isclose(q[...,1]/p[1],k,rtol=2e-4,atol=1e-7)
    fail|=~torch.isfinite(q+h).all(-1)
    if task=='B':
        lk=k.log()-math.log(1e5)
        fail|=(~torch.isclose(lk[:,0]-lk[:,1],(k[:,0]/k[:,1]).log(),atol=2e-6,rtol=1e-5))[:,None]
    return int(fail.sum()),fail.numel()
@torch.no_grad()
def predict(m,dm,idx):
    m.eval().cuda();vals=[];bad=total=0
    for b in batches(dm.split[idx],dm.d):
        x,_=dm.get(b);x=[v.cuda() if torch.is_tensor(v) else v for v in x]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=m(x)
            if m.kind=='pore':
                v,n=physical(m.net(x,physical=True),m.task);bad+=v;total+=n
        vals.append(decode(z,m.task).cpu().numpy())
    return np.vstack(vals),bad,total

def fit(task,kind,seed,fold,split,d,t,run,info,profile=False,cache=None):
    L.seed_everything(seed,workers=True)
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    run.mkdir(parents=True,exist_ok=True)
    def model():
        if kind.startswith('spb'):return Spb(len(t[split[0][0]]))
        return PoreCavNet('CO2' if task=='A' else 'C3',direct=kind=='direct')
    train=np.stack([t[i] for i in split[0]])
    dm=Data(d,t,split,seed,cache);m=Module(model(),kind,task,train,run)
    count=sum(p.numel() for p in m.net.parameters())
    trainer=L.Trainer(accelerator='gpu',devices=1,precision='bf16-mixed',max_epochs=1 if profile else cfg['epochs'],logger=False,enable_checkpointing=False,enable_model_summary=False,enable_progress_bar=False,gradient_clip_val=1.,num_sanity_val_steps=0,default_root_dir=str(run))
    trainer.fit(m,datamodule=dm)
    ck=restore(run)
    new=Module(model(),kind,task,train,run)
    new.net.load_state_dict(ck['state'],strict=True)
    pv,bad,n=predict(new,dm,1)
    actual=decode(torch.tensor(np.stack([t[i] for i in split[1]])),task).numpy()
    replay=float(abs(pv-actual)[:,:(3 if task=='A' else 1)].mean())
    assert math.isclose(replay,ck['val'],rel_tol=.005,abs_tol=1e-5),(replay,ck['val'])
    result=dict(**info,task=task,kind=kind,fold=fold,seed=seed,params=count,steps=trainer.global_step,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),val_replay=replay,curve=m.curve,speed=float(np.median([e[2] for e in m.curve])),violations=bad,checks=n)
    write(run/'training.json',result)
    if kind=='pore' and (bad or result['speed']<15):raise RuntimeError('STOP physics/throughput '+str(result))
    if profile:return
    pred,bad,n=predict(new,dm,2)
    write(run/'checks.json',dict(violations=bad,checks=n))
    if bad:raise RuntimeError('STOP physics')
    return pred

def profile(task):
    panel=guard();info=gpu()
    with open(O/'geometry.pkl','rb') as f:d=pickle.load(f)
    fold=0;train,val,_=partition(panel,task,fold)
    train=random.Random(7).sample(train,256)
    fit(task,'pore',7,fold,(train,val[:64],[]),d,targets(panel,task),O/('profile'+task),info,True)
if __name__=='__main__':profile(sys.argv[1])
