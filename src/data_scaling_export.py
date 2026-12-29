"""Release 16 matched points plus 2 strictly contextual points without fitting."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from harness import read, emit
from supp4b import A, B, DEST, OUT, Q, SIZES, NAMES, PARTS, cohort, readjson, write, digest, manifest
from supp_verify import validate_manifest, MODELS, audit_rows
from q3metrics import COLS


def reference(ids):
    npz=OUT/"independent_tree.npz"
    csv=Q/"runs/independent/0/lightgbm/pred.csv"
    assert digest(npz)=="24f1a6bf7bd0b6ceeb31f332408d052b8ff8779d7e0c710c01e2fe15bd598739"
    assert digest(csv)=="7f406cb9e50687ce6bdb475f8e9172d171eb00a6821101a916e4783c9d727a55"
    rows=read(csv)
    assert len(rows)==2800 and all((r["kind"],r["seed"],r["fold"])==("lightgbm","1","0") for r in rows)
    by_key={(r["sample_id"],r["task"]):r for r in rows}
    assert len(by_key)==2800
    idx=[COLS[:14].index(k) for k in NAMES[:7]]
    with np.load(npz) as src:
        assert list(src["ids"])==ids
        for k,col in (("pred","prediction"),("y","truth")):
            arr=[[float(by_key[c,t][col]) for t in COLS[:14]] for c in ids]
            np.testing.assert_array_equal(src[k],arr)
        z=src["pred"][:,idx]
        y=src["y"][:,idx].astype(float)
    v={}
    for name,sl in (("CO2",slice(0,5)),("N2",slice(5,7))):
        a=z[:,sl]
        v[name]=(a<0).any(1)|(np.diff(a,axis=1)<0).any(1)
    row=dict(model="lightgbm",n_train=97862,scope="context_only",seed=1,source="verified_97862_uptake_only",
        n_eval=200,n_N2_heat=0,CO2_q_mae=abs(z[:,:5]-y[:,:5]).mean(),N2_q_mae=abs(z[:,5:]-y[:,5:]).mean(),
        CO2_violations=int(v["CO2"].sum()),N2_violations=int(v["N2"].sum()),
        raw_violations=int((v["CO2"]|v["N2"]).sum()),pred_sha256=digest(npz))
    return row,by_key,{str(p):digest(p) for p in (npz,csv)}


def run():
    assert digest(DEST/"SHA256SUMS")=="32c42eccdb911018528243c333f95add8e2c266c76f4603f8dc9b329120eef9f"
    for folder in [DEST,B,OUT/"repr_probe"]:
        validate_manifest(folder)
    assert readjson(OUT/"repr_probe/metadata.json")["tsne"]["random_state"]==42
    meta,pop,split=cohort()
    ids=split[2]
    assert len(pop["independent"])==97862 and len(set(meta[c]["group"] for c in ids))==12
    assert len(set(pop["independent"]+split[1]+ids))==98262
    for k in ["group","sha256"]:
        groups=[{v for c in s for v in meta[c][k].split("|")} for s in [pop["independent"],split[1],ids]]
        assert len(set.union(*groups))==sum(map(len,groups))
    previous=set()
    splits=read(B/"nested_splits.csv")
    for n in SIZES:
        parts=[[r["sample_id"] for r in splits if int(r["n_train"])==n and r["split"]==p] for p in PARTS]
        assert parts[1:]==split[1:] and previous<set(parts[0])<=set(split[0])
        previous=set(parts[0])
        assert len(previous)==len(parts[0])==n
    folder=OUT/"data_scaling"
    folder.mkdir(exist_ok=True)
    rows=[r for r in read(B/"scaling.csv") if r["scope"]=="matched" or r["model"]=="unified"]
    tree,archive,src=reference(ids)
    rows.append(tree)
    for r in rows:
        r["run_id"]=f'{r["model"]}_{r["n_train"]}'
    emit(folder/"scaling_metrics.csv",rows)
    rows=read(folder/"scaling_metrics.csv")
    assert len(rows)==18 and {r["run_id"] for r in rows}=={f"{m}_{n}" for m in MODELS for n in SIZES}|{"unified_97862","lightgbm_97862"}
    raw=defaultdict(list)
    for r in read(B/"raw_predictions.csv"):
        raw[r["model"],r["n_train"]].append(r)
    errors=[]
    for r in rows:
        assert r["seed"]=="1" and r["n_eval"]=="200"
        if r["run_id"]=="lightgbm_97862":
            assert not r["CO2_heat_mae"] and not r["N2_heat_mae"]
            allbad=set()
            for gas in ("CO2","N2"):
                keys=[k for k in NAMES[:7] if k.startswith(gas)]
                bad=set()
                err=[]
                for c in ids:
                    a=[float(archive[c,k]["prediction"]) for k in keys]
                    y=[float(archive[c,k]["truth"]) for k in keys]
                    err.extend(abs(p-t) for p,t in zip(a,y))
                    if min(a)<0 or sorted(a)!=a:
                        bad.add(c)
                assert int(r[gas+"_violations"])==len(bad)
                allbad.update(bad)
                errors.append(abs(float(r[gas+"_q_mae"])-sum(err)/len(err)))
            assert len(allbad)==int(r["raw_violations"])
            continue
        group=raw[r["model"],r["n_train"]]
        assert len(group)==2800 and set(i["sample_id"] for i in group)==set(ids)
        assert all(float(i["truth"])==float(archive[i["sample_id"],i["target"]]["truth"])
                   for i in group if i["target"] in NAMES[:7])
        for key,value in audit_rows(group).items():
            errors.append(abs(float(r[key])-value))
    assert max(errors)<1e-12 and len(errors)==138
    info=readjson(B/"metadata.json")
    info.update(reference="97862 context_only. Unified is the verified 14-target run. Archived LightGBM used independent 300-round regressors for 14 loadings across four gases, no heats. Only CO2/N2 loadings scored here. Missing heat metrics are blank. n_N2_heat counts scored structures.",
        command="bash scripts/arch_cpu.sh src/data_scaling_export.py",source_sha256=digest(Path(__file__)),
        input_directory=str(B),input_manifest=digest(B/"SHA256SUMS"),reference_sources=src,
        verification=dict(matched=16,context_only=2,eval_families=12,numeric_checks=len(errors),
            max_delta=max(errors),archived_tree_prediction_pairs=2800,tree_violation_counts_checked=3,
            nested=True,split_overlap=dict(id=0,family=0,cif=0)))
    write(folder/"scaling_summary.json",info)
    manifest(folder)
    validate_manifest(folder)
    print("verified",info["verification"],tree)


if __name__=="__main__":
    run()
