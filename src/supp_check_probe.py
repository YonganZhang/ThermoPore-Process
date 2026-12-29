"""Recompute the frozen probe using normal equations and verify every clustered draw."""
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from supp4b import A, DEST, OUT, cohort, readjson, write
from q3metrics import COLS


def check():
    meta,pop,split = cohort()
    ids = sum(split,[])
    d = pd.read_csv(A/"tsne.csv",float_precision="round_trip")
    assert d.sample_id.tolist()==ids
    assert d.family.tolist()==[meta[i]["group"] for i in ids]
    assert d.groupby("family").fold.nunique().max()==1
    assert d.fold.value_counts().sort_index().tolist()==[4994,200,84,59,59]
    assert len({meta[c]["sha256"] for c in ids})==5396
    with np.load(A/"frozen_features.npz") as src:
        assert list(src["ids"])==ids
        x = src["x"].astype(float)
    idx = {c:i for i,c in enumerate(pop["full"])}
    ii = [idx[c] for c in ids]
    with np.load(OUT/"full_arrays.npz") as src:
        np.testing.assert_array_equal(src["y"][ii,:len(COLS)],d[COLS].to_numpy())
        np.testing.assert_array_equal(src["x"][ii,-5:],d[[j["key"] for j in readjson(A/"metadata.json")["geometry"]]].to_numpy().astype("f"))
    draws = readjson(A/"draws.json")
    members = [np.flatnonzero(d.family==g) for g in draws["families"]]
    ix = [np.concatenate([members[j] for j in draw]) for draw in draws["draws"]]
    assert len(ix)==200
    errors = []
    for kind,n in [("probe",6),("other_pressures",4)]:
        for label,reps in [("pooled",1),("folds",5),("bootstrap",200)]:
            rows = pd.read_csv(A/f"{kind}_{label}.csv")
            assert len(rows)==n*reps
            for row in rows.itertuples():
                y = d[row.target].to_numpy()
                z = d["oof_"+row.target].to_numpy()
                sel = np.arange(len(y))
                if label=="folds":
                    te = d.fold.to_numpy()==row.fold
                    sel = np.where(te)[0]
                    tr = (~te)&np.isfinite(y)
                    mu,sd = x[tr].mean(0),x[tr].std(0)
                    v = (x-mu)/np.where(sd==0,1,sd)
                    b = np.linalg.solve(v[tr].T@v[tr]+np.eye(v.shape[1]),v[tr].T@(y[tr]-y[tr].mean()))
                    np.testing.assert_allclose(v[te]@b+y[tr].mean(),z[te],rtol=1e-8,atol=1e-7)
                if label=="bootstrap":
                    sel = ix[row.rep]
                sel = sel[np.isfinite(y[sel])]
                y,z = y[sel],z[sel]
                assert len(y)==row.n
                scores = [1-np.sum((y-z)**2)/np.sum((y-y.mean())**2),np.corrcoef(y,z)[0,1],
                        np.abs(y-z).mean(),np.sqrt(np.mean((y-z)**2))]
                errors.append(max(abs(np.array(scores)-[row.r2,row.pearson_r,row.mae,row.rmse])))
    assert max(errors)<1e-9
    xy = TSNE(**readjson(A/"metadata.json")["tsne"]).fit_transform(x)
    np.testing.assert_array_equal(xy,d[["tsne_x","tsne_y"]].to_numpy().astype("f"))
    result = dict(n_ids=len(d),n_families=d.family.nunique(),fold_sizes=d.groupby("fold").size().tolist(),
            normal_equation_checks=50,score_rows=len(errors),max_score_delta=max(errors),tsne_replay="exact float32")
    write(DEST/"s3_check.json",result)
    print(result)


if __name__=="__main__":
    check()
