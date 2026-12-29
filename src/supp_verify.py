"""Verify 4B budgets, validation selection, target joins and raw scores before publication."""
import collections
import math
from pathlib import Path
import numpy as np
from harness import read, emit
from supp4b import A,B,DEST,RUN,SIZES,LOCK,OUT,NAMES,PARTS,COLUMNS,cohort,digest,readjson,write,manifest

REFERENCE = OUT/"export_for_process_4b_unified"
MODELS = ("unified","phys","spb_multi","lightgbm")
PANELS = {"CO2_q":slice(0,5),"N2_q":slice(5,7),"CO2_heat":slice(7,12),"N2_heat":slice(12,14)}
PARS = {"unified":410996,"phys":71272,"spb_multi":153339297}


def validate_manifest(folder):
    for line in (folder/"SHA256SUMS").read_text().splitlines():
        h,k = line.split("  ",1)
        assert digest(folder/k)==h,k


def budgets():
    meta,pop,orig = cohort()
    assert digest(OUT/"full_arrays.npz")==readjson(LOCK)["hashes"]["arrays"]
    with np.load(OUT/"full_arrays.npz") as a:
        assert list(a["ids"])==pop["full"]
        y = dict(zip(pop["full"],a["y"][:,COLUMNS].astype(float),strict=True))
        x = dict(zip(pop["full"],a["x"][:,:11],strict=True))
    nested = read(B/"nested_splits.csv")
    assert len(nested)==sum(SIZES)+1600
    previous=set()
    for n in SIZES:
        block = [r for r in nested if int(r["n_train"])==n]
        assert all(r["cif_sha256"]==meta[r["sample_id"]]["sha256"] and
                   r["family"]==meta[r["sample_id"]]["group"] for r in block)
        split = [[r["sample_id"] for r in block if r["split"]==key] for key in PARTS]
        assert split[1:]==orig[1:] and len(set(split[0]))==len(split[0])==n
        assert previous<set(split[0])<=set(orig[0])
        previous=set(split[0])
        counts=collections.Counter(meta[c]["group"] for c in split[0])
        assert sorted(counts.values())==[1,1,n-2]
        for k in ("sha256","group"):
            groups=[{v for c in s for v in meta[c][k].split("|")} for s in split]
            assert len(set.union(*groups))==sum(map(len,groups))
        ids=sum(split,[])
        yield n,split,np.stack([y[c] for c in ids]),np.stack([x[c] for c in ids]),meta


def prediction(model,n,split,y,x):
    folder=RUN/f"{model}_{n}"
    spec=readjson(folder/"split.json")
    assert spec["columns"]==NAMES and spec["seed"]==1
    assert spec["split"]==dict(zip(PARTS,split))
    fit=readjson(folder/"fit.json")
    assert fit["seed"]==1 and fit["split_sha256"]==digest(folder/"split.json")
    curve=readjson(folder/"curve.json")
    assert len(curve)==fit["epochs"] and all(r["n"]==n for r in curve)
    key="best_val" if model=="spb_multi" else "val"
    vals=[r[key] for r in curve]
    assert int(np.argmin(vals))==fit["epoch"] and min(vals)==fit["best_val"]
    with np.load(folder/"pred.npz") as src:
        assert list(src["ids"])==split[2]
        z=src["pred"].astype(float)
        va=src["validation"].astype(float)
    assert z.shape==va.shape==(200,14) and np.isfinite(z+va).all()
    val=(np.abs(va[:,:7]-y[n:n+200,:7])/y[:n,:7].std(0)).mean()
    np.testing.assert_allclose(val,fit["val_replay"],rtol=2e-6,atol=1e-7)
    np.testing.assert_allclose(val,fit["best_val"],rtol=0.005 if model=="spb_multi" else 3e-5,atol=1e-6)
    if model=="lightgbm":
        import lightgbm as lgb
        zz = np.column_stack([lgb.Booster(model_file=str(folder/f"tree{j}.txt")).predict(x[n:],num_threads=1) for j in range(14)])
        np.testing.assert_allclose(zz,np.vstack([va,z]),atol=1e-12,rtol=1e-12)
    else:
        assert fit["params"]==PARS[model] and fit["device"]["smi"].startswith("1,")
        assert fit["peak_reserved"]<=fit["device"]["cap"]<=40*2**30
        assert digest(folder/"best.pt")==fit["sha256"]
    return z,dict(best_epoch_zero_based=fit["epoch"],validation_mae_std=val,
                  peak_reserved=fit.get("peak_reserved",""),pred_sha256=digest(folder/"pred.npz"))


def metrics(z,y):
    flags=[(v<0).any(1)|(np.diff(v,axis=1)<0).any(1) for v in (z[:,:5],z[:,5:7])]
    scores={k+"_mae":float(np.nanmean(abs(y[:,s]-z[:,s]),axis=0).mean()) for k,s in PANELS.items()}
    return dict(**scores,raw_violations=int((flags[0]|flags[1]).sum()),CO2_violations=int(flags[0].sum()),
                N2_violations=int(flags[1].sum()),nonpositive_heat_ids=int((z[:,7:]<=0).any(1).sum()))


def audit_rows(rows):
    by_id=collections.defaultdict(dict)
    errors=collections.defaultdict(list)
    for r in rows:
        c,k,v=r["sample_id"],r["target"],float(r["prediction"])
        assert k not in by_id[c] and math.isfinite(v)
        by_id[c][k]=v
        if r["truth"]!="":
            errors[k].append(abs(v-float(r["truth"])))
    assert len(by_id)==200 and list(errors)==NAMES
    assert list(map(len,errors.values()))==[200]*12+[159]*2
    bad={"CO2":set(),"N2":set()}
    for c,d in by_id.items():
        assert set(d)==set(NAMES)
        for gas in bad:
            v=[d[k] for k in NAMES if k.startswith(gas+"_q_")]
            if min(v)<0 or sorted(v)!=v:
                bad[gas].add(c)
    maes={k:math.fsum(v)/len(v) for k,v in errors.items()}
    return {p+"_mae":np.mean([m for k,m in maes.items() if k.startswith(p+"_")]) for p in PANELS} | {
        "raw_violations":len(set.union(*bad.values())),"CO2_violations":len(bad["CO2"]),
        "N2_violations":len(bad["N2"]),"nonpositive_heat_ids":sum(
            min(d[k] for k in NAMES if "_heat_" in k)<=0 for d in by_id.values())}


def main():
    validate_manifest(A)
    assert readjson(DEST/"s3_check.json")["tsne_replay"]=="exact float32"
    assert readjson(DEST/"input_check.json")["nonblind_grid_matches"]==5396
    assert digest(REFERENCE/"SHA256SUMS")=="16dd6023d452c454c00afa5d9ae39e06e877a6f7d903ca36b20756a870f4197f"
    validate_manifest(REFERENCE)
    aligned=read(REFERENCE/"aligned.csv")
    historical={(r["model"],r["panel"]):float(r["mae"]) for r in read(REFERENCE/"metrics.csv")}
    violations={r["model"]:int(r["any_bad_ids"]) for r in read(REFERENCE/"violations.csv")
                if r["gas"]=="either" and float(r["tolerance"])==0}
    raw,table,details=[],[],[]
    for n,split,y,x,meta in budgets():
        ids=split[2]
        assert [(r["sample_id"],r["task"]) for r in aligned]==[(c,k) for c in ids for k in NAMES]
        truth=y[-200:]
        np.testing.assert_array_equal(truth,np.array([float(r["truth"] or "nan") for r in aligned]).reshape(200,14))
        current=[(m,n) for m in MODELS]
        if n==4996:
            current.extend([("unified",97862),("phys",97862)])
        for model,size in current:
            old=size>=4996 and model!="lightgbm"
            if old:
                name="spb_multi" if model=="spb_multi" else f"{model}_{size}"
                z=np.array([float(r[name]) for r in aligned]).reshape(200,14)
                extra=dict(best_epoch_zero_based="",validation_mae_std="",peak_reserved="",pred_sha256=digest(REFERENCE/"aligned.csv"))
            else:
                z,extra=prediction(model,size,split,y,x)
            stats=metrics(z,truth)
            if old:
                for panel in PANELS:
                    np.testing.assert_allclose(stats[panel+"_mae"],historical[name,panel],atol=1e-12,rtol=0)
                assert stats["raw_violations"]==violations[name]
            common=dict(model=model,n_train=size,seed=1,scope="context_only" if size==97862 else "matched",
                        source="verified_4B_reuse" if old else "new_fit")
            table.append(dict(**common,n_eval=200,n_N2_heat=159,**stats,**extra))
            for j,k in enumerate(NAMES):
                good=np.isfinite(truth[:,j])
                details.append(dict(**common,target=k,n=int(good.sum()),mae=float(abs(z[good,j]-truth[good,j]).mean())))
                for i,c in enumerate(ids):
                    raw.append(dict(**common,sample_id=c,family=meta[c]["group"],target=k,
                               truth=truth[i,j] if good[i] else "",prediction=z[i,j]))
    assert len(table)==18 and len(raw)==50400
    emit(B/"scaling.csv",table)
    emit(B/"raw_predictions.csv",raw)
    emit(B/"per_pressure.csv",details)
    raw=read(B/"raw_predictions.csv")
    discrepancies=[]
    for row in read(B/"scaling.csv"):
        group=[r for r in raw if all(r[k]==row[k] for k in ("n_train","model","seed"))]
        assert len(group)==2800
        for k,v in audit_rows(group).items():
            discrepancies.append(abs(float(row[k])-v))
    assert max(discrepancies)<1e-12
    write(B/"metadata.json",dict(split_sha256=digest(LOCK),archive_sha256=digest(REFERENCE/"SHA256SUMS"),
        sample="seed 1; preserve both singleton families and take nested prefixes of a NumPy default_rng(1) permutation of the 4994-member family; restore 4B order. No val/test overlap in family, ID or CIF. Same 200 validation and 200 evaluation IDs (12 eval families).",
        counts=[500,1000,2000,4996],params=PARS,baseline="SpbNet externally pretrained. Matched Phys has 71272 parameters. No historical 4996 14-label tree found. LightGBM first fit for all budgets, arch_prepare.compact stats[:11] from geometry.features, 14 boosters, shared round minimizing validation score up to 300.",
        training="Same 14 pressure-specific 298 K targets, no missing-label imputation. Selection by minimum validation MAE of seven loadings divided by training population SD then averaged. Budgets SpbNet 20, Phys 72, Unified 48 epochs, select best checkpoint.",
        units="q mol/kg; heat kJ/mol; suffix bar. Arithmetic mean of per-pressure MAEs. Raw predictions unchanged. N2 heat 159 observed at each pressure, all other targets 200.",
        raw_violations="Count unique structures with any strictly negative uptake or any decrease across successive pressures within CO2 or N2. Zero tolerance. Heat signs separate.",
        reference="97862 context only. Same evaluation set. Phys trained on more gases. 4996 neural predictions copied from verified aligned.csv, no retraining.",
        verification=dict(raw_rows=len(raw),score_comparisons=len(discrepancies),max_delta=max(discrepancies)),
        max_peak_bytes=max(r["peak_reserved"] or 0 for r in table)))
    manifest(B)
    files=sorted([p for p in RUN.glob("*/*") if p.is_file()])
    (DEST/"runs.sha256").write_text("".join(f"{digest(p)}  {p.relative_to(DEST)}\n" for p in files))
    code=sorted([*Path("src").glob("supp*.py"),*Path("scripts").glob("supp*.sh"),
                 *[Path("src")/(k+".py") for k in ("arch_coal","arch_coal_spb","arch_coal_phys",
                   "arch_unified_train","arch_unified","arch_unified_data","arch_unified_cache",
                   "arch_train","arch_data","arch_net","arch_arrays","arch_mix","arch_prepare",
                   "baseline","geometry","harness","q3metrics","q3train","q3data")],
                 Path("configs/q3.json"),Path("scripts/arch.sh"),Path("scripts/arch_cpu.sh")])
    (DEST/"code.sha256").write_text("".join(f"{digest(p)}  {p}\n" for p in code))
    write(DEST/"reproduction.json",dict(
        root=str(Path.cwd()),base_commit="d3f2b69ce22ba50abcd762313790a8264e07848f",
        steps=["bash scripts/supp_start.sh "+s for s in ("probe","check-probe","inputs","trees","scale","verify")],
        execution="Use a fresh stage3_supp output directory for fitting, with existing immutable 4B assets. Run long steps via gaia-bg-retry. GPU 1 only for probe and scale. Check nvidia-smi first. No fitting for pre-existing 4996 neural or 97862 context endpoints.",
        verification="Run code.sha256 from project root, all other manifests from their parent directory. verify requires local training artifacts, no training. Refit may vary at floating-point precision. Seed 1 only.",
        s3_replay="Deterministic torch reductions, CUBLAS_WORKSPACE_CONFIG=:4096:8. Against archived development predictions max relative discrepancy 1.532e-5 or less, within initial 2e-5 relative tolerance."))
    keys=["s3/SHA256SUMS","s4/SHA256SUMS","s3_check.json","input_check.json","reproduction.json","runs.sha256","code.sha256"]
    (DEST/"SHA256SUMS").write_text("".join(f"{digest(DEST/k)}  {k}\n" for k in keys))
    validate_manifest(DEST)
    print("verified",len(table),max(discrepancies),digest(DEST/"SHA256SUMS"))


if __name__=="__main__":
    main()
