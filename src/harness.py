"""Explicit train, predict, evaluate and historical replay boundaries."""
import argparse,csv,json,math,statistics,os
from pathlib import Path
KEY=('task','seed','sample_id')
def evaluate(pred,truth,metric='mae'):
    def indexed(rows,col):
        table={}
        for r in rows:
            k=(r['task'],int(r['seed']),r['sample_id'])
            y=float(r[col])
            if not k[0] or not k[2] or k in table or not math.isfinite(y):raise ValueError((col,k))
            table[k]=y
        if not table:raise ValueError('empty input')
        return table
    a=indexed(pred,'prediction');b=indexed(truth,'truth')
    if a.keys()!=b.keys(): raise ValueError('unmatched prediction and truth IDs')
    if metric not in ('mae','rmse'):raise ValueError(metric)
    groups={}
    for k in sorted(a):groups.setdefault(k[:2],[]).append((a[k],b[k]))
    out=[]
    for (task,seed),rows in groups.items():
        n=len(rows); err=[abs(p-y) for p,y in rows]
        avg=statistics.fmean(t for _,t in rows); ss=sum(e**2 for e in err); den=sum((y-avg)**2 for _,y in rows)
        out.append(dict(task=task,seed=seed,n=n,metric=metric,value=statistics.fmean(err) if metric=='mae' else math.sqrt(ss/n),r2=1-ss/den if den else None,worst5_sse_share=sum(e**2 for e in sorted(err)[-5:])/ss if ss else 0))
    return out
def checkpoint(run):return Path(run)/'best.pt'
def save(run,obj):
    import torch
    p=checkpoint(run);p.parent.mkdir(parents=True,exist_ok=True)
    torch.save(obj,p.with_suffix('.part'));p.with_suffix('.part').replace(p)
def restore(run):
    import torch
    return torch.load(checkpoint(run),map_location='cpu',weights_only=True)
def read(path):
    with open(path) as f:return list(csv.DictReader(f))
def emit(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['fit','predict','eval','replay'])
    p.add_argument('--run',type=Path,required=True);p.add_argument('--input',type=Path)
    p.add_argument('--model',choices=['mean','median'],default='mean')
    p.add_argument('--metric',choices=['mae','rmse'],default='mae')
    a=p.parse_args();d=a.run
    if a.action=='fit':
        rows=read(a.input)
        save(d,dict(model=a.model,location=getattr(statistics,a.model)(float(r['truth']) for r in rows)))
    elif a.action=='predict':
        obj=restore(d)
        emit(d/'pred.csv',[dict(**{k:r[k] for k in KEY},prediction=obj['location']) for r in read(a.input)])
    else:
        if a.action=='eval':
            pred,truth=read(d/'pred.csv'),read(d/'truth.csv')
        else:
            if not a.input:p.error('replay requires an explicit source')
            pred=truth=read(a.input)
        print(json.dumps(evaluate(pred,truth,a.metric),allow_nan=False))
if __name__=='__main__':main()
