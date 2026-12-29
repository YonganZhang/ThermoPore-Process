"""Complete the prescribed sensitivity matrix for the lowest-work feasible MOFs."""
from q3sweep import check
from q3screen import W,write,panel,runmany,json,output
from harness import read
def winners():
    p=panel()
    primary='coal_15_4600_2400'
    rows=[check(W/primary,c) for c,t in p.items() if t['task']=='coal']
    assert len(rows)==93
    best=sorted((r for r in rows if r['meets_target']),key=lambda x:(x['kWh_t_CO2'],x['id']))[:3]
    selected=[r['id'] for r in best]
    old=json.loads((W/'shortlist.json').read_bytes())['ids']['coal']
    todo=sorted(set(selected)-set(old))
    jobs=[]
    for c in todo:
        for y in [15,4,30]:
            for pi,pl in [(5000,2000),(4600,2400),(8000,1000),(8000,3000),(8000,5000),(12000,7500),(15000,10000)]:
                if y==15 and (pi,pl) in [(8000,5000),(4600,2400)]:continue
                jobs.append((c,p[c],y/100,100000,pi,pl,f'coal_{y}_{pi}_{pl}'))
    assert len(jobs)==19*len(todo)
    write(W/'winner_policy.json',dict(criterion='Top 3 least work among feasible 15% CO2, 1/.046/.024 bar hMOFs. Exploratory, evaluated after panel extension.',top=selected,extra=todo,n=len(jobs)))
    return jobs
def cases():
    extra=json.loads((W/'winner_policy.json').read_bytes())['n']
    rows=[r for tag in ['baseline','sensitivity','extended']+(['winners'] if extra else []) for r in read(W/(tag+'.csv'))]
    assert len(rows)==len({(r['basis'],r['id']) for r in rows})==329+extra
    from q3steady import verify
    for j,r in enumerate(rows):
        if r['css']=='True':continue
        src=check(W/r['basis'],r['id'])
        t=verify(src)
        if t['valid']:rows[j]={k:str(v) if v is not None else '' for k,v in t.items()}
    return rows
if __name__=='__main__':
    tasks=winners()
    if tasks:
        pending=[a for a in tasks if not (W/a[-1]/(a[0]+'.json')).exists()]
        if pending:runmany(pending,10,'additional')
        output([check(W/a[-1],a[0]) for a in tasks],'winners')
    import os,subprocess,sys,time
    from pathlib import Path
    path=Path('./tmp/spb_q32_longcss.log')
    for _ in range(240):
        if not path.exists() or '"event": "job_finished"' in path.read_text().strip().splitlines()[-1]:break
        time.sleep(15)
    else:raise TimeoutError('pending CSS retry')
    subprocess.run([sys.executable,'-B','src/q3steady.py'],check=True)
    from q3disconnect import main
    main()
    collected=cases()
    from q3screen import emit
    fields=sorted({k for x in collected for k in x})
    emit(W/'all_beds.csv',[{k:x.get(k,'') for k in fields} for x in collected])
