"""GPU 0 only. No Q3.3 path or fallback weights. Seed 1 until both gates."""
import os,time,random,gc,json,sys,subprocess,pickle,math
from pathlib import Path
import torch
import numpy as np
import lightning as L
from torch.utils.data import DataLoader
from pore import PoreCavNet,pack,isotherm
from harness import save,restore,emit
from q3data import Q,graphs,cohort,sha,write,C3
from q3metrics import CFG,CH,GASES,columns,targets,group_folds,partition,record,compare,tree
def gpu():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
    cmd=['nvidia-smi','--query-gpu=index,name,memory.free,power.draw,power.limit','--format=csv,noheader,nounits']
    report=subprocess.check_output(cmd,text=True,timeout=15)
    print(report)
    row=report.splitlines()[0].split(', ')
    assert row[0]=='0' and 'A800' in row[1] and float(row[3])<.9*float(row[4])
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    free,total=torch.cuda.mem_get_info()
    limit=min(36*2**30,min(int(row[2])*2**20,free)*2//3-2*2**30)
    if limit<8*2**30:raise RuntimeError('GPU 0 headroom')
    torch.cuda.set_per_process_memory_fraction(limit/total)
    torch.set_num_threads(2)
    return dict(limit_bytes=limit,report=report,torch=str(torch.__version__),lightning=L.__version__)
class Multi(PoreCavNet):
    def __init__(self,task):
        super().__init__('C3' if task==C3 else 'CO2')
        self.task=task
        if task!=C3:
            self.gas=torch.tensor([[.4401,.25,0,1],[.1604,.25,.5,0],[.2801,0,0,0],[.02016,0,.25,0]])
            if task==CH:self.gas=self.gas[1:3]
        self.register_buffer('ps',torch.tensor([.1,1.,10.] if task==CH else [p for v in GASES.values() for p in v]),persistent=False)
    def forward(self,x,physical=False):
        raw=super().forward(x,physical=True)
        if physical:return raw
        if self.task==C3:
            _,k,_=isotherm(raw,self.ps[:1]);lk=k.log()-math.log(1e5)
            return torch.stack([lk[:,0]-lk[:,1],lk[:,0],lk[:,1]],1)
        q,k,h=isotherm(raw,self.ps)
        if self.task==CH:return q.flatten(1)
        # Raw b is always defined at that gas's reference temperature.
        # The 77 K H2 output uses ten g/L per unit of latent capacity.
        return torch.cat([q[:,0,:5],q[:,1,5:10],q[:,2,10:12],10*q[:,3,12:],
                          h[:,0,:5],h[:,1,5:10],h[:,2,10:12],h[:,3,12:]],1)
    def transfer(self,ck):
        weights=dict(ck['state']);weights['gas']=self.gas
        self.load_state_dict(weights,strict=True)
def physics(raw):
    p=raw.new_tensor([0.,1e-8,.01,.05,.1,.5,.9,1,2,2.5,4.5,10,100])
    q,k,h=isotherm(raw,p)
    invalid=(q[...,0]!=0)|(q.diff()<-1.e-6).any(-1)|~torch.isclose(q[...,1]/p[1],k,atol=1e-8,rtol=5e-5)
    invalid|=~torch.isfinite(q+h).all(-1)|(k<=0)
    if raw.shape[1]==2:
        wrong=~torch.isclose((k[:,0]/k[:,1]).log(),k[:,0].log()-k[:,1].log(),atol=2e-6,rtol=1e-5)
        invalid|=wrong[:,None]
    return invalid
def batches(ids,d,small,train):
    budget=CFG['transfer_budget' if small else 'atom_budget']
    cap=CFG['transfer_batch' if small else 'max_batch']
    ids=list(ids)
    if train:random.Random(CFG['seed']).shuffle(ids)
    out=[];n=0
    for c in ids:
        sz=len(d[c][0])
        if out and (sz+n>budget or len(out)>=cap):
            yield out;out=[];n=0
        out.append(c);n+=sz
    if out:yield out
class Data(L.LightningDataModule):
    def __init__(self,d,t,split,small,cache=None):
        super().__init__();self.d=d;self.t=t;self.split=split;self.small=small;self.cache=cache
    def get(self,ids):
        x=pack([self.d[c] for c in ids]) if self.cache is None else self.cache.batch(ids,'cpu')
        return x,torch.from_numpy(np.stack([self.t[c] for c in ids]))
    def loader(self,j):
        batches_=list(batches(self.split[j],self.d,self.small,j==0))
        return DataLoader(batches_,batch_size=None,shuffle=j==0,num_workers=0,pin_memory=True,collate_fn=self.get)
    def train_dataloader(self):return self.loader(0)
    def val_dataloader(self):return self.loader(1) if self.split[1] else []
class Train(L.LightningModule):
    def __init__(self,net,task,kind,y,folder,epochs):
        super().__init__();self.net=net;self.task=task;self.kind=kind;self.folder=folder;self.epochs=epochs
        self.register_buffer('mu',torch.from_numpy(np.nanmean(y,0,dtype=np.float64).astype('f4')))
        self.register_buffer('std',torch.from_numpy(np.nanstd(y,0,dtype=np.float64).astype('f4')).clamp_min(1e-5))
        if not torch.isfinite(self.mu+self.std).all():raise ValueError('empty label column')
        self.best=math.inf;self.curve=[]
    def forward(self,x):
        z=self.net(x)
        return z if self.kind=='pore' else z*self.std+self.mu
    def on_train_epoch_start(self):
        self.start=time.monotonic();self.n=0;self.losses=[]
    def training_step(self,batch,batch_idx):
        x,y=batch;z=self(x)
        valid=y.isfinite()
        loss=torch.nn.functional.smooth_l1_loss((z-self.mu)/self.std,(y.nan_to_num()-self.mu)/self.std,reduction='none',beta=.3)
        loss=loss.masked_fill(~valid,0).sum()/valid.sum().clamp_min(1)
        self.losses.append(loss.detach());self.n+=len(y)
        if batch_idx%500==0:
            value=float(loss.detach())
            if not math.isfinite(value):raise FloatingPointError(self.n)
            print(self.task,self.current_epoch,self.n,'loss',round(value,5),'peak_MB',torch.cuda.max_memory_reserved()//2**20)
        return loss
    def on_validation_epoch_start(self):self.errors=[]
    def validation_step(self,batch,batch_idx):
        x,y=batch;z=self(x)
        if self.task==C3:z=z.exp();y=y.exp()
        n=min(len(columns(self.task)),z.shape[1])
        err=(z[:,:n]-y[:,:n]).abs()
        if self.task not in (C3,CH):err=err/self.std[:n]
        if not torch.isfinite(z).all():raise FloatingPointError('prediction')
        self.errors.append(err)
    def checkpoint(self,value):
        save(self.folder,dict(state=self.net.state_dict(),epoch=self.current_epoch,mu=self.mu,std=self.std,val=value))
    def on_validation_epoch_end(self):
        value=float(torch.cat(self.errors).nanmean())
        if not math.isfinite(value):raise FloatingPointError('val')
        if value<self.best:self.best=value;self.checkpoint(value)
    def on_train_epoch_end(self):
        loss=float(torch.stack(self.losses).mean())
        if not math.isfinite(loss):raise FloatingPointError(self.n)
        if self.task=='full':self.checkpoint(None)
        row=dict(epoch=self.current_epoch,loss=loss,n=self.n,speed=self.n/(time.monotonic()-self.start),peak_reserved=torch.cuda.max_memory_reserved(),best_val=self.best if math.isfinite(self.best) else None)
        self.curve.append(row);write(self.folder/'curve.json',self.curve);print(self.folder,row)
    def configure_optimizers(self):
        lr=1e-5 if self.kind!='pore' else 2e-4 if self.task not in (C3,CH) else 5e-5
        opt=torch.optim.AdamW(self.parameters(),lr=lr,weight_decay=.01,foreach=True)
        return [opt],[torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=self.epochs,eta_min=lr*.1)]
@torch.no_grad()
def predict(m,dm,j):
    m.eval().cuda();z=[];fail=[]
    for ids in batches(dm.split[j],dm.d,dm.small,False):
        x,_=dm.get(ids)
        x=[v.cuda() if torch.is_tensor(v) else v for v in x]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=m(x)
            if m.kind=='pore':fail.append(physics(m.net(x,physical=True)))
        if m.task==C3:pred=pred.exp()
        z.append(pred.cpu().numpy())
    if fail:
        all_bad=torch.cat(fail)
        write(m.folder/f'physics_{j}.json',dict(n=all_bad.numel(),bad=int(all_bad.sum())))
        if all_bad.any():raise RuntimeError('physics')
    return np.vstack(z)
def fit(task,kind,d,t,split,folder,cache=None,profile=False):
    L.seed_everything(1,workers=True);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    folder.mkdir(parents=True,exist_ok=True)
    tr,va,ev=split
    y=np.stack([t[c] for c in tr])
    if kind=='pore':
        net=Multi(task)
        if task in (C3,CH):net.transfer(restore(Q/'full'))
    else:
        from baseline import Spb
        net=Spb(y.shape[1])
    count=sum(p.numel() for p in net.parameters())
    if kind=='pore':assert count==7592652,count
    epochs=1 if profile else CFG['transfer_epochs' if task in (C3,CH) else 'full_epochs']
    m=Train(net,task,kind,y,folder,epochs)
    dm=Data(d,t,split,task in (C3,CH) or cache is not None,cache)
    trainer=L.Trainer(accelerator='gpu',devices=1,precision='bf16-mixed',max_epochs=epochs,logger=False,enable_checkpointing=False,enable_progress_bar=False,enable_model_summary=False,gradient_clip_val=1.,num_sanity_val_steps=0,limit_val_batches=1.0 if va else 0,default_root_dir=str(folder))
    trainer.fit(m,datamodule=dm)
    assert len(m.curve)==epochs and all(r['n']==len(tr) for r in m.curve)
    ck=restore(folder);m.net.load_state_dict(ck['state'],strict=True)
    write(folder/'train.json',dict(seed=1,task=task,kind=kind,params=count,selected=ck['epoch'],n=len(tr),steps=trainer.global_step,sha256=sha((folder/'best.pt').read_bytes())))
    if task=='full':
        assert ck['epoch']==epochs-1
        return
    pred=predict(m,dm,2)
    return pred[:,:len(columns(task))]
def load_graphs(key,pop):
    data={}
    for shard in graphs(key):data.update(shard)
    assert set(data)==set(pop[key])
    return data
def gate(folds,meta,pop,other):
    results=[]
    for task in (C3,CH):results+=compare(task,folds[task],targets(task,pop[task]),other)
    emit(Q/('core_vs_'+other+'.csv'),results)
    ok=all(x['won'] for x in results)
    write(Q/('gate_'+other+'.json'),dict(status='CONTINUE' if ok else 'STOP',metrics=results))
    print('Core gate',other,ok,results)
    return ok
def main():
    info=gpu();meta,pop=cohort()
    assert pop==json.loads((Q/'cohort.json').read_bytes())
    folds=group_folds(meta,pop)
    assert folds==json.loads((Q/'folds.json').read_bytes())
    if sys.argv[1]=='profile':
        p=Q/'graphs/full-0000.pkl';b=p.read_bytes()
        assert sha(b)==json.loads(p.with_suffix('.json').read_bytes())['sha256']
        d=pickle.loads(b);assert set(d)<=set(pop['full'])
        tr=list(d);t=targets('full',tr)
        fit('full','pore',d,t,(tr,[],[]),Q/'smoke',profile=True)
        net=Multi('full');net.load_state_dict(restore(Q/'smoke')['state']);net.eval().cuda()
        with torch.no_grad():
            raw=net(pack(list(d.values())[:8],'cuda'),True);assert not physics(raw).any()
        print('smoke only',info);return
    if sys.argv[1]!='seed1':raise ValueError(sys.argv[1])
    assert sha((Q/'cohort.json').read_bytes())==json.loads((Q/'index.json').read_bytes())['cohort']
    write(Q/'gpu.json',info)
    d=load_graphs('full',pop);t=targets('full',pop['full'])
    fit('full','pore',d,t,(pop['full'],[],[]),Q/'full')
    del d,t;gc.collect()
    d=load_graphs('core',pop)
    for task in (C3,CH):
        t=targets(task,pop[task])
        for f in range(5):
            split=partition(folds[task],f)
            folder=Q/'runs'/task/str(f)/'pore'
            z=fit(task,'pore',d,t,split,folder)
            record(task,'pore',f,split[2],t,z,folder);gc.collect()
    if not gate(folds,meta,pop,'lightgbm'):return
    from q3spb import remaining
    remaining(d,meta,pop,folds)
if __name__=='__main__':main()
