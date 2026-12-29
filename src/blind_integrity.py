"""Cross-audit the sealed snapshot without importing the upstream evaluator."""
import collections
import datetime as dt
import json
import math
import zipfile
from pathlib import Path

import numpy as np
from blind_replay import A,B,DIGESTS,KEYS,LOCK,Q,ROOT,panel,read,records,save,sha,table

def load(p): return json.loads(p.read_bytes())

def scan_splits(ids):
    held={r['group'] for r in ids.values()}
    digest={h for r in ids.values() for h in r['sha256'].split('|') if h}
    locked=load(A/'locked_blind_families.json')['groups']
    assert {g:sorted(c for c,v in ids.items() if v['group']==g) for g in held}=={g:sorted(v) for g,v in locked.items()}
    assert len(held)==236
    meta={r['id']:r for r in read(A/'splits.csv')}
    assert {c:v for c,v in meta.items() if v['role']=='blind'}==ids
    cohort=load(Q/'cohort.json')
    pools=dict(all_nonblind=meta.keys()-ids.keys(),**cohort)
    arch=Q.parent/'stage3_q3_arch'
    for name in ('4996','97862'):
        sp=load(arch/'unified'/('unified_'+name)/'split.json')['split']
        src=load(arch/'coal_4996/split.json')['split'] if name=='4996' else cohort
        for k,v in sp.items():
            assert sorted(v)==sorted(src[k])
            pools[name+'_'+k]=v
    for task,folds in load(Q/'folds.json').items():
        assert sorted(sum(folds,[]))==sorted(cohort[task])
        for f,test in enumerate(folds):
            val=folds[(f+1)%5]
            train=set(cohort[task])-set(test)-set(val)
            for part,members in [('train',train),('val',val),('test',test)]:
                pools[f'{task}_{f}_{part}']=members
    prior={r['pool']:r for r in read(B/'overlap.csv')}
    rows=[]
    for k,v in pools.items():
        vs=set(v)
        assert len(vs)==len(v)
        groups={meta[c]['group'] for c in vs}
        hashes={h for c in vs for h in meta[c]['sha256'].split('|') if h}
        overlaps=[len(vs&ids.keys()),len(groups&held),len(hashes&digest)]
        row=dict(pool=k,ids=len(vs),families=len(groups),hashes=len(hashes),
                 overlap_id=overlaps[0],overlap_family=overlaps[1],overlap_sha=overlaps[2])
        row['matches']=all(int(prior[k][t])==x for t,x in row.items() if t!='pool')
        rows.append(row)
    table('overlap',rows,ROOT)
    assert prior.keys()==pools.keys() and all(r['matches'] for r in rows)
    assert not any(r[k] for r in rows for k in ('overlap_id','overlap_family','overlap_sha'))
    return len(rows)

def snapshot(data):
    # Extract just the scored physical channels from the already-opened archive.
    truth={}
    names=dict(CarbonDioxide='CO2',Nitrogen='N2',Methane='CH4',Hydrogen='H2',Xenon='Xe',Krypton='Kr')
    with zipfile.ZipFile(B/'hmof_blind.zip') as archive:
        for name in archive.namelist():
            item=json.loads(archive.read(name))
            c=name[:-5]
            for kind,suffix in [('heats','heat'),('isotherms','q')]:
                for series in item[kind]:
                    assert series['pressureUnits']=='bar'
                    for point in series['isotherm_data']:
                        p=point['pressure']
                        for row in point['species_data']:
                            gas=names[row['name']]
                            if gas=='CH4' and p==35: continue
                            assert series['temperature']==(77 if gas=='H2' else 273 if gas in ('Xe','Kr') else 298)
                            assert series['adsorptionUnits']==('kj/mol' if suffix=='heat' else 'g/l' if gas=='H2' else 'mol/kg')
                            assert row['composition']==dict(Xe=.2,Kr=.8).get(gas,1)
                            k=f'{gas}_{suffix}_{p:g}'
                            assert (c,k) not in truth
                            truth[c,k]=row['adsorption']
    for _,(c,*v) in load(B/'benchmark_blind.json')['ch4n2']:
        for k,z in zip(KEYS['core'],v[:6],strict=True):
            truth[c,k]=float(z) if z else None
    actual={(c,k):x for ds in KEYS for c,d in data[ds,'oracle'].items() for k,x in d.items()}
    diff=[(c,k,x,truth.get((c,k))) for (c,k),x in actual.items() if truth.get((c,k))!=x]
    assert not diff and truth.keys()<=actual.keys(),(diff[:4],list(truth.keys()-actual.keys())[:5])
    return dict(slots=len(actual),observed=sum(x is not None for x in actual.values()),mismatches=len(diff))

def scores(y,z):
    e=np.abs(z-y)
    den=np.square(y-y.mean()).sum()
    return dict(mae=e.mean(),r2=1-np.square(e).sum()/den if den else None,
                top5_sse=np.square(np.sort(e)[-5:]).sum(),
                p95_rmse=np.sqrt(np.square(e[e>=np.quantile(e,.95)]).mean()))

def accuracy(ids,data):
    by_key={}; support={}; groups=collections.defaultdict(list)
    for (ds,m),pred in data.items():
        if m=='oracle' or m.endswith('_c3'): continue
        for k in sorted(next(iter(pred.values()))):
            panel=k.rsplit('_',1)[0]
            use={c:r[k] for c,r in data[ds,'oracle'].items() if r[k] is not None}
            key=(ds,m,panel,k)
            by_key[key]=scores(np.array(list(use.values())),np.array([pred[c][k] for c in use]))
            support[key]=(set(use),len(use))
            groups[ds,m,panel].append(key)
    for key,items in groups.items():
        by_key[key+('macro',)]={stat:np.mean([by_key[x][stat] for x in items]) for stat in by_key[items[0]]}
        support[key+('macro',)]=(set.union(*(support[x][0] for x in items)),sum(support[x][1] for x in items))
    out=[]
    for r in read(B/'metrics.csv'):
        key=tuple(r[t] for t in ('dataset','model','panel','target'))
        chosen,n=support[key]
        assert len(chosen)==int(r['n_ids']) and len({ids[c]['group'] for c in chosen})==int(r['families']) and n==int(r['n_labels'])
        x=by_key[key][r['metric']]
        y=float(r['value'])
        out.append(dict(**{k:r[k] for k in ('dataset','model','panel','target','metric','n_labels')},
                        recomputed=x,reported=y,abs_diff=abs(x-y),matches=math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-10)))
    table('scores',out,ROOT)
    assert len(out)==4*len(by_key)==904 and all(r['matches'] for r in out)
    gains=[]
    for r in read(B/'paired.csv'):
        def get(m): return by_key[r['dataset'],m,r['panel'],r['target']][r['metric']]
        gain=(get(r['candidate'])-get(r['reference']))*(1 if r['metric']=='r2' else -1)
        gains.append(abs(gain-float(r['gain'])))
    assert len(gains)==1884 and max(gains)<1e-9,max(gains)
    return dict(scores=len(out),maes=sum(r['metric']=='mae' for r in out),max_diff=max(r['abs_diff'] for r in out),
                pair_gain_count=len(gains),pair_gain_max_diff=max(gains))

def flags(z,panels):
    values=[]
    for name in panels:
        seq=[z[k] for k in sorted((k for k in z if k.startswith(name+'_')),key=lambda k:float(k.split('_')[-1]))]
        assert len(seq)>=2
        values.append(seq)
    neg=any(min(v)<0 for v in values)
    bad=any(min(v)<=0 for v in values)
    dec=any(any(a>b for a,b in zip(v,v[1:])) for v in values)
    return dict(negative=neg,nonpositive=bad,decreasing=dec,negative_or_decreasing=neg or dec,bad=bad or dec)

def physics(data):
    out=[]
    joint=dict(hmof=['CO2_q','N2_q'],core=['CH4_loading','N2_loading'])
    for r in read(B/'violations.csv'):
        ds,m,scope,gas=[r[k] for k in ('dataset','model','scope','panel')]
        pred=data[ds,m]
        cases=pred if scope=='all' else data[ds,'oracle']
        checks=[flags(pred[c],joint[ds] if gas=='joint' else [gas]) for c in cases]
        counts={k:sum(v[k] for v in checks) for k in checks[0]}
        assert len(checks)==int(r['n'])
        match=all(int(r[k])==v for k,v in counts.items()) and math.isclose(counts['bad']*100/len(checks),float(r['bad_pct']))
        out.append(dict(dataset=ds,model=m,scope=scope,panel=gas,n=len(checks),**counts,matches=match))
    table('violations',out,ROOT)
    assert len(out)==98 and all(r['matches'] for r in out)
    heats=read(B/'heat_sign.csv')
    for r in heats:
        checks=[sum(x<=0 for k,x in z.items() if k.startswith(r['panel']+'_')) for z in data['hmof',r['model']].values()]
        assert sum(checks)==int(r['nonpositive_points']) and sum(x>0 for x in checks)==int(r['nonpositive_ids'])
    hrows=[]
    for r in read(B/'henry.csv'):
        model=r['model']
        pred=data['core',model]
        ratios=[]
        for z in pred.values():
            if 'C3H8_Henry_298K' in z:
                h8,h6=z['C3H8_Henry_298K'],z['C3H6_Henry_298K']
                assert min(h8,h6)>0
                ratios.append(abs(z['S_inf']/(h8/h6)-1))
        nbad=sum(d>1e-5 for d in ratios) if ratios else None
        nonpositive=sum(v['S_inf']<=0 for v in pred.values())
        assert int(r['profiles'])==len(pred)==265 and int(r['nonpositive_S'])==nonpositive
        assert int(r['testable'])==bool(ratios) and (int(r['identity_bad']) if ratios else None)==nbad
        hrows.append(dict(model=model,profiles=len(pred),testable=len(ratios),nonpositive_S=nonpositive,
                          identity_bad=nbad,max_relative_error=max(ratios,default=None)))
    table('henry',hrows,ROOT)
    exclusions=[]
    for r in read(B/'process_ready.csv'):
        ds,c=r['dataset'],r['sample_id']
        if int(r['common_positive']): continue
        for (source,m),z in data.items():
            if source!=ds or not all(k in z[c] for k in KEYS[ds]): continue
            row=z[c]
            missing=[k for k in KEYS[ds] if row[k] is None]
            neg=[k for k in KEYS[ds] if row[k] is not None and row[k]<=0]
            f=flags(row,joint[ds]) if not missing else {}
            exclusions.append(dict(dataset=ds,id=c,model=m,missing='|'.join(missing),nonpositive_keys='|'.join(neg),**f))
    table('excluded',exclusions,ROOT)
    support=read(B/'process_support.csv')
    accepted=collections.Counter()
    for r in support:
        ds,m,c=r['dataset'],r['model'],r['sample_id']
        ref=data[ds,'oracle'].get(c,{})
        complete=bool(ref) and all(ref[k] is not None for k in KEYS[ds])
        positive=complete and all(ref[k]>0 for k in KEYS[ds])
        status=flags(data[ds,m][c],joint[ds])
        allowed=positive and not status['nonpositive']
        checks=dict(table_present=bool(ref),complete_reference=complete,reference_positive=positive,
                    all_positive=not status['nonpositive'],decreasing=status['decreasing'],reader_accepted=allowed)
        assert all(int(r[k])==v for k,v in checks.items()),(r,checks)
        accepted[ds,m]+=allowed
    for r in read(B/'process_reader.csv'):
        assert int(r['reader_accepted'])==accepted[r['dataset'],r['model']]
    return dict(violation_rows=len(out),heat_sign_rows=len(heats),henry_models=len(hrows),support_rows=len(support))

def audit():
    ids,data=records()
    props=panel(ids,data)
    assert props==load(ROOT/'panel.json')
    assert sha(A/'splits.csv')=='3b7152b3fdf3699bd926a161ff6d9cb312c8cd56cc4b03018cd2d0ac128c79f2'
    opens=load(B/'opened.json')
    frozen=load(B/'freeze.json')
    assert opens['prediction_sha256']==DIGESTS['predictions.sha256']
    assert opens['sources_sha256']==DIGESTS['preopen_source.sha256']
    assert opens['freeze_sha256']==frozen['manifest']==DIGESTS['frozen.sha256']
    assert frozen['lock']==LOCK
    opened=dt.datetime.fromisoformat(opens['timestamp']).timestamp()
    sealed=(B/'predictions.sha256').stat().st_mtime
    assert dt.datetime.fromisoformat(frozen['timestamp']).timestamp()<sealed<opened<(B/'truth.csv').stat().st_mtime
    counts={}
    for name in ('predictions.sha256','preopen_source.sha256','partial.sha256','opened.sha256'):
        entries=(B/name).read_text().splitlines()
        for line in entries:
            h,path=line.split(maxsplit=1)
            assert sha(Path(path))==h,path
        counts[name]=len(entries)
    assert (B/'opening.log').read_text().count('OPEN ')==1
    result=dict(source_hashes={p.name:sha(p) for p in sorted(B.iterdir()) if p.is_file()},
        before_open_seconds=opened-sealed,manifests=counts,blind_ids=len(ids),blind_groups=236,
        supervised_pools=scan_splits(ids),snapshot=snapshot(data),scores=accuracy(ids,data),physics=physics(data),
        scope='Supervised development splits only. External pretraining membership and completeness of historical logs cannot be inferred from file hashes.')
    save(ROOT/'audit.json',result)
    print(result['scores'],result['physics'])

if __name__=='__main__': audit()
