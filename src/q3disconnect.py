"""Paired panel audit. No extrapolation to unselected library members."""
import itertools,math,json
from statistics import median
from scipy.stats import spearmanr
from q3screen import W,emit,write,panel
from q3sweep import check
from harness import read
def ranked(rows,key):
    return {r['id']:i for i,r in enumerate(sorted(rows,key=lambda r:(-r[key],r['id'])),1)}
def stats(rows,x,y):
    diff=[(r[x]-s[x])*(r[y]-s[y]) for r,s in itertools.combinations(rows,2)]
    rx=ranked(rows,x);ry=ranked(rows,y)
    return dict(n=len(rows),score=x,outcome=y,
        spearman=float(spearmanr([r[x] for r in rows],[r[y] for r in rows]).statistic),
        discordant=sum(d<0 for d in diff),comparable=sum(d!=0 for d in diff),
        top10_overlap=sum(rx[c]<=10 and ry[c]<=10 for c in rx))
def audit(basis,p):
    coal=basis.startswith('coal')
    rows=[];refs=[];omitted=[]
    for cid in sorted(p):
        a=p[cid]
        if a['task']!=('coal' if coal else 'cbm'):continue
        r=check(W/basis,cid)
        if not r['css'] and (W/(basis+'_retry')/(cid+'.json')).exists():
            from q3steady import verify
            r=verify(r)
        if not r['valid']:
            omitted.append(cid);continue
        score=min(r['purity_pct']/95,r['recovery_pct']/90) if coal else r['purity_pct']/90
        q=a['q'][0]
        rows.append(dict(id=cid,basis=basis,selection='|'.join(a['tags']),compliance=score,
            purity_pct=r['purity_pct'],recovery_pct=r['recovery_pct'],meets_target=r['meets_target'],
            work=r['kWh_t_CO2' if coal else 'kWh_Nm3_CH4'],productivity_t_m3_d=r['productivity_t_m3_d'],
            heat_measured=a['raw_heat'][0],static_high=q[-1],static_point=q[2],working=q[2]-q[0 if coal else 1]))
    if coal:
        for c in ('CALF-20','13X'):
            t=check(W/basis,c)
            refs.append(dict(id=c,valid=t['valid'],meets_target=t['meets_target'],work=t['kWh_t_CO2'],productivity=t['productivity_t_m3_d']))
    else:
        aps={a['id']:float(a['aps']) for a in read(W/'panel.csv') if a['task']=='cbm'}
        for r in rows:r['aps']=aps[r['id']]
    keys=['static_high','static_point','working'] if coal else ['static_high','working','aps']
    summary=[stats(rows,k,'compliance') for k in keys]
    for k in keys+['compliance']:
        order=ranked(rows,k)
        for r in rows:r['rank_'+k]=order[r['id']]
    feasible=sorted([r for r in rows if r['meets_target']],key=lambda r:r['work'])
    for r in rows:
        r['rank_work_feasible']=feasible.index(r)+1 if r in feasible else None
        r['pareto_feasible']=r in feasible and not any(
            s['work']<=r['work'] and s['productivity_t_m3_d']>=r['productivity_t_m3_d'] and
            (s['work']<r['work'] or s['productivity_t_m3_d']>r['productivity_t_m3_d']) for s in feasible)
        for t in refs:
            r['dominates_'+t['id']]=bool(r in feasible and t['meets_target'] and r['work']<t['work'] and r['productivity_t_m3_d']>t['productivity'])
    emit(W/('rank_'+basis+'.csv'),rows)
    bins=[]
    if coal:
        for lo in range(15,55,5):
            for scope in ['selected_panel','stratified_only']:
                use=[r for r in rows if r['heat_measured'] and lo<=r['heat_measured']<lo+5 and
                     (scope=='selected_panel' or 'Qst' in r['selection'])]
                passing=[r for r in use if r['meets_target']]
                bins.append(dict(scope=scope,low=lo,high_exclusive=lo+5,n=len(use),n_meeting=len(passing),
                    pass_fraction=len(passing)/len(use) if use else None,
                    median_compliance=median(r['compliance'] for r in use) if use else None,
                    median_kWh_t_passing=median(r['work'] for r in passing) if passing else None))
        emit(W/('heat_'+basis+'.csv'),bins)
    return dict(valid=len(rows),omitted=omitted,pass_count=len(feasible),references=refs,
        passing_by_work=[r['id'] for r in feasible],best_compliance=max(rows,key=lambda r:r['compliance'])['id'],
        static_disconnect=summary,heat_bins_with_ge3_passing=[b for b in bins if b['n_meeting']>=3])
def main():
    p=panel()
    summary={s:audit(s,p) for s in ['coal','coal_15_4600_2400','cbm']}
    summary['interpretation']='Panel only. Static high 2.5 bar CO2 or 10 bar CH4, point 0.1 bar CO2, working 0.1-0.01 or 10-1. Compliance=min(purity/95,recovery/90) for CO2 or purity/90 for methane (percent units). Ties broken by ID for top-k only. Rank work only among target-meeting materials. CO2 kWh/t, methane kWh/Nm3. Heat bins use observed low-P heats only. No causal optimum. Second coal condition selected after initial sweep.'
    write(W/'disconnect.json',summary)
    print('pass',[(k,r['pass_count']) for k,r in summary.items() if isinstance(r,dict)])
if __name__=='__main__':main()
