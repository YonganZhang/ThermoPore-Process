"""Retry failed CSS at identical physical settings without replacing the attempt."""
from q3screen import solve,panel,W,write,emit,json,ProcessPoolExecutor,as_completed
from q3sweep import check
import fcntl
def retry(r):
    cid=r['id'];label=r['basis']+'_retry'
    with (W/(label+'_'+cid+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (W/label/(cid+'.json')).exists():return check(W/label,cid)
        return solve((cid,panel().get(cid),r['y'],r['P_high_bar']*1e5,r['P_int_bar']*1e5,r['P_low_bar']*1e5,label),limit=3600)
def verify(r):
    dest=W/(r['basis']+'_retry')
    c=r['id'];t=check(dest,c)
    before=json.loads((W/r['basis']/(c+'.input.json')).read_bytes())
    after=json.loads((dest/(c+'.input.json')).read_bytes())
    before['value0']['Cycle']['Number_Of_Cycles']=3600
    assert before==after and not r['css']
    return t
if __name__=='__main__':
    jobs=[]
    for f in W.glob('coal*/*.json'):
        if '.input' in f.name or f.parent.name.endswith('_retry'):continue
        r=json.loads(f.read_bytes())['result']
        if not r['css']:jobs.append(r)
    print('CSS retries',len(jobs))
    with ProcessPoolExecutor(max_workers=4) as ex:
        for fut in as_completed([ex.submit(retry,r) for r in jobs]):
            t=fut.result();print(t['basis'],t['id'],t['cycles'],t['valid'])
    for r in jobs:verify(r)
