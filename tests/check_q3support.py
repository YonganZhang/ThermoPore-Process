"""Report label coverage and bounds without changing losses or target values."""
import numpy as np
from q3data import labels,Q,write
from q3metrics import COLS
if __name__=='__main__':
    x=np.array([[row.get(k,np.nan) for k in COLS] for row in labels().values()])
    cols={}
    for k,col in zip(COLS,x.T,strict=True):
        v=col[np.isfinite(col)]
        cols[k]=dict(n=len(v),missing=len(col)-len(v),negative=int((v<0).sum()),
                     min=float(min(v)),median=float(np.median(v)),max=float(max(v)))
        if '_heat_' in k:cols[k].update(below_1=int((v<1).sum()),above_66=int((v>66).sum()))
    h=x[:,14:]
    info=dict(n=len(x),complete_q=int(np.isfinite(x[:,:14]).all(1).sum()),
              any_heat=int(np.isfinite(h).any(1).sum()),complete_heat=int(np.isfinite(h).all(1).sum()),
              heat_outside_head=int(((h<1)|(h>66)).sum()),finite_heat=int(np.isfinite(h).sum()),columns=cols)
    print({k:v for k,v in info.items() if k!='columns'})
    write(Q/'support.json',info)
