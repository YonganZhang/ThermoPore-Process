"""Separate 97,862-training context. Never changes the matched 4B cohort or files."""
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from coal_metrics import (COSTS, METRICS, confusion, decorate, ledger_check, selection,
                          stats, verify_deck, verify_fit, write_manifest)
from coal_replay import COAL, EXPORT, LOCK, ROOT, read, quality, save, sha, solve, table

MODEL='phys_97862'
DST=ROOT/'context_97862'

def inputs():
    assert sha(EXPORT/'SHA256SUMS')==LOCK
    for line in (EXPORT/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split()
        assert sha(EXPORT/name)==digest
    export=EXPORT.parent/'export_for_process/hmof_co2_n2_phys_seed1.csv'
    assert sha(export)==json.loads((EXPORT/'metadata.json').read_bytes())['source_sha256'][str(export)]
    props=json.loads((ROOT/'panel.json').read_bytes())['ids']
    original={r['sample_id']:r for r in read(export)}
    aligned={(r['sample_id'],r['task']):float(r[MODEL]) for r in read(EXPORT/'aligned.csv')}
    assert len(props)==len(original)==200 and props.keys()==original.keys()
    for c,prop in props.items():
        assert original[c]['family']==prop['family']
        q=[aligned[c,k] for k in COAL]
        assert q==[float(original[c][k]) for k in COAL] and not any(quality(q).values())
        prop[MODEL]=dict(q=q,raw=q)
    return props

def report(props):
    ref={}; pred={}; files=[]; detail=[]
    for c,p in props.items():
        base=ROOT/'runs/oracle'/(c+'.json')
        dest=DST/'runs'/MODEL/(c+'.json')
        a=json.loads(base.read_bytes())
        b=json.loads(dest.read_bytes())
        assert b['id']==a['id']==c and b['model']==MODEL and b['q']==p[MODEL]['q']
        files.append(dest)
        if 'sites' in b:
            verify_fit(b)
            path=dest.with_suffix('.deck')
            control=verify_deck(path,c,p,b)
            if 'sites' in a: assert verify_deck(base.with_suffix('.deck'),c,p,a)==control
            files.append(path)
        if 'sha' in b:
            assert sha(path)==b['sha']
            ledger_check(b)
        decorate(a)
        decorate(b)
        ref[c],pred[c]=a,b
        fields=('status','valid','fit_rmse','raw_bad','pass_95_90','tea_valid',*METRICS,'sha','error')
        detail.append(dict(id=c,family=p['family'],model=MODEL,oracle_sha256=sha(base),
                           fit_converged=b.get('fit',{}).get('converged'),**{k:b.get(k) for k in fields}))
    common=sorted(c for c in props if ref[c]['valid'] and pred[c]['valid'])
    metrics=[]; ranks=[]
    for key in METRICS:
        subset=[c for c in common if key in ref[c] and key in pred[c]]
        if subset: metrics.append(dict(model=MODEL,**stats(subset,ref,pred,key)))
        if key in ('work',*COSTS):
            for k in (1,3,5,10):
                ranks.append(dict(model=MODEL,n=len(subset),**selection(subset,ref,pred,key,k)))
    table('process',detail,DST)
    table('metrics',metrics,DST)
    table('ranking',ranks,DST)
    table('classification',[dict(model=MODEL,**confusion(common,ref,pred,r)) for r in ('both','purity')],DST)
    save(DST/'run_info.json',dict(model=MODEL,training_n=97862,heldout_n=len(props),
          label='Context only. Larger supervised training set. Excluded from matched comparison.',
          common=len(common),source_sha256=sha(Path(__file__)),panel_sha256=sha(ROOT/'panel.json'),
          export_sha256=LOCK,valid=sum(r['valid'] for r in pred.values()),
          fit_failed=sum(r['status']=='fit_failure' for r in pred.values()),
          budget_exhausted=sum(r.get('fit',{}).get('converged') is False for r in pred.values())))
    write_manifest(DST,files)
    print('context verified',len(common),len(files))

if __name__=='__main__':
    props=inputs()
    (DST/'runs'/MODEL).mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(9) as pool:
        jobs=[pool.submit(solve,c,MODEL,props[c],DST) for c in sorted(props)]
        for i,f in enumerate(as_completed(jobs),1):
            r=f.result()
            print(i,len(jobs),r['id'],r['status'],r.get('error',''),round(r['seconds'],2))
    report(props)
