"""Read out the frozen pre-head features. No fine-tuning or treatment of missing heats as zero."""
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupKFold
from sklearn.manifold import TSNE
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from scipy.stats import pearsonr
import torch
from arch_unified import Unified
from arch_unified_data import assemble, get_batch, ROOT
from arch_data import gpu
from harness import restore
from q3metrics import COLS
from supp4b import A, LOCK, OUT, cohort, digest, manifest, readjson, write

GEO = ["pld","lcd","void_fraction","surface_area_m2g","surface_area_m2cm3"]
HEAT = [k for k in COLS if k.startswith("CO2_heat_")]
TARGETS = GEO + ["CO2_heat_0.1"]


@torch.inference_mode()
def extract(ids,pop):
    info = gpu()
    torch.set_num_threads(1)
    torch.manual_seed(1)
    torch.set_float32_matmul_precision("high")
    torch.use_deterministic_algorithms(True)
    path = ROOT/"unified_97862"
    fit = readjson(path/"fit.json")
    assert digest(path/"best.pt") == fit["sha256"] == "57fec827a6759bed7641ba84f92ee758b440858c3f1d38d1705870f841ecf4d6"
    spec = readjson(path/"split.json")
    assert spec["split"] == {k:pop[k] for k in ("independent","val","test")}
    assert digest(ROOT/"full.json") == spec["graph_sha256"]
    assert digest(OUT/"full_arrays.npz") == spec["features_sha256"] == readjson(LOCK)["hashes"]["arrays"]
    fields, graph, y = assemble("full",ids,pop,"cuda")
    net = Unified(fields[0].shape[1]).cuda().eval().requires_grad_(False)
    net.load_state_dict(restore(path)["state"],strict=True)
    x = torch.cat([net.features(*get_batch(fields,graph,ix)) for ix in np.array_split(np.arange(len(ids)),108)])
    assert x.shape == (5396,128) and x.isfinite().all()
    with np.load(path/"pred.npz") as ref:
        assert list(ref["ids"]) == ids[-200:]
        z = torch.cat([net(*get_batch(fields,graph,ix)) for ix in np.array_split(np.arange(5196,5396),4)])
        delta = np.abs(z.cpu().numpy().astype(float)-ref["pred"])
        info.update(max_absolute_replay_delta=float(delta.max()),max_relative_replay_delta=float((delta/ref["pred"]).max()))
        np.testing.assert_allclose(z.cpu().numpy(),ref["pred"],rtol=2e-5,atol=1e-6)
    info.update(checkpoint_sha256=fit["sha256"],peak_reserved=torch.cuda.max_memory_reserved())
    print("Frozen embedding", x.shape, info)
    return x.cpu().numpy(),fields[0][:,-5:].cpu().numpy(),graph.na,info


def scores(y,pred,ix):
    t,z = y[ix],pred[ix]
    ok = np.isfinite(t)
    t,z = t[ok],z[ok]
    return dict(n=len(t),r2=float(r2_score(t,z)),pearson_r=float(pearsonr(t,z).statistic),
                mae=float(abs(t-z).mean()),rmse=float(np.mean((t-z)**2)**0.5))


def run():
    meta,pop,split = cohort()
    ids = sum(split,[])
    x,geo,na,info = extract(ids,pop)
    np.savez(A/"frozen_features.npz",ids=ids,x=x)
    idx = {c:i for i,c in enumerate(pop["full"])}
    ii = [idx[c] for c in ids]
    with np.load(OUT/"hmof_geometry.npz") as src:
        assert list(src["ids"]) == pop["full"]
        g = src["x"][ii]
        np.testing.assert_array_equal(g.astype("f"),geo)
    with np.load(OUT/"full_arrays.npz") as src:
        labels = src["y"][ii,:len(COLS)]
    fam = np.array([meta[c]["group"] for c in ids])
    df = pd.DataFrame(dict(sample_id=ids,family=fam,n_atoms=na,split=np.repeat(["train","val","eval"],[4996,200,200])))
    df[GEO] = g
    df[COLS] = labels.astype(float)
    df["CO2_delta_0.1_0.01"] = df["CO2_q_0.1"]-df["CO2_q_0.01"]
    df["CO2_delta_2.5_0.1"] = df["CO2_q_2.5"]-df["CO2_q_0.1"]
    df["CO2_delta_0.5_0.05"] = df["CO2_q_0.5"]-df["CO2_q_0.05"]
    groups = np.unique(fam)
    assert len(groups)==16
    rng = np.random.default_rng(1)
    members = [np.flatnonzero(fam==k) for k in groups]
    draws = rng.integers(len(groups),size=(200,len(groups)))
    samples = [np.concatenate([members[j] for j in row]) for row in draws]
    write(A/"draws.json",dict(families=groups.tolist(),draws=draws.tolist()))
    folds,boot,overall = [],[],[]
    x = x.astype(float)
    for name in GEO+HEAT:
        y = df[name].to_numpy()
        pred = np.full(len(df),np.nan)
        for f,(tr,te) in enumerate(GroupKFold(5).split(x,groups=fam)):
            assert not set(fam[tr]) & set(fam[te])
            tr = tr[np.isfinite(y[tr])]
            sc = StandardScaler().fit(x[tr])
            m = Ridge(alpha=1.,solver="cholesky").fit(sc.transform(x[tr]),y[tr])
            pred[te] = m.predict(sc.transform(x[te]))
            df.loc[te,"fold"] = f
            folds.append(dict(target=name,primary=int(name in TARGETS),fold=f,train_n=len(tr),
                              eval_families=len(set(fam[te])),**scores(y,pred,te)))
        assert np.isfinite(pred).all()
        df["oof_"+name] = pred
        overall.append(dict(target=name,primary=int(name in TARGETS),**scores(y,pred,np.arange(len(df)))))
        for b,ix in enumerate(samples):
            boot.append(dict(target=name,primary=int(name in TARGETS),rep=b,**scores(y,pred,ix)))
    df["fold"]=df["fold"].astype(int)
    for k,rows in [("folds",folds),("bootstrap",boot),("pooled",overall)]:
        frame = pd.DataFrame(rows)
        frame[frame.primary==1].to_csv(A/f"probe_{k}.csv",index=False)
        frame[frame.primary==0].to_csv(A/f"other_pressures_{k}.csv",index=False)
    print(pd.DataFrame(overall))
    ts = TSNE(n_components=2,perplexity=30,learning_rate="auto",max_iter=1000,init="pca",random_state=1,n_jobs=1,verbose=1)
    embedding = ts.fit_transform(x)
    assert np.isfinite(embedding).all()
    df["tsne_x"],df["tsne_y"] = embedding.T
    df.to_csv(A/"tsne.csv",index=False)
    write(A/"metadata.json",dict(features="unified_97862, Unified.features after fusion before head, eval, float32, 128 dimensions",
        device=info,split_sha256=digest(LOCK),geometry_sha256=digest(OUT/"hmof_geometry.npz"),
        geometry_source="src/arch_mix.py main geom.append, mofdb.zip / <sample_id>.json, same order as src/arch_arrays.py build x[:,166:171]",
        geometry=[dict(index=i,key=k,meaning=m,unit=u) for i,(k,m,u) in enumerate(zip(GEO,["pore limiting diameter","largest cavity diameter","void fraction","gravimetric surface area","volumetric surface area"],["Å","Å","1","m²/g","m²/cm³"]))],
        labels="src/audit.py hmof, src/arch_arrays.py build. Gas_q_bar in mol/kg (H2 g/L), gas_heat_bar in kJ/mol, 298 K (H2 77 K). Delta = high minus low mol/kg. Blank means unobserved. n_atoms from periodic graph.",
        primary=TARGETS,pressure="0.1 bar chosen for the flue-gas endpoint. All remaining CO2 pressures supplied separately.",
        limitation="Readout only. All 5 geometry columns enter the encoder directly. 4996 rows belong to its supervised fit, 200 to model selection and 200 to development evaluation. OOF grouping applies only to Ridge. Largest family has 4994 structures. Bootstrap distributions can be multimodal.",
        probe="GroupKFold(5), observed training rows only, fold-local StandardScaler and Ridge(alpha=1, intercept, cholesky); 200 paired family draws with replacement on fixed OOF predictions, no refit",
        tsne=ts.get_params(),tsne_input="unscaled 128D, float64, one CPU thread",kl=float(ts.kl_divergence_),
        versions=[str(torch.__version__),sklearn.__version__,np.__version__]))
    manifest(A)


if __name__=="__main__":
    run()
