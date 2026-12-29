"""Reproject the immutable 4B embeddings on CPU with the corrected seed."""
import os
import shutil
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from supp4b import A, DEST, OUT, cohort, digest, manifest, readjson, write
from supp_verify import validate_manifest


def export():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    assert digest(DEST/"SHA256SUMS")=="32c42eccdb911018528243c333f95add8e2c266c76f4603f8dc9b329120eef9f"
    validate_manifest(DEST)
    validate_manifest(A)
    meta,pop,split = cohort()
    ids=sum(split,[])
    folder=OUT/"repr_probe"
    folder.mkdir(exist_ok=True)
    info=readjson(A/"metadata.json")
    assert digest(OUT/"unified/unified_97862/best.pt")==info["device"]["checkpoint_sha256"]
    with np.load(A/"frozen_features.npz") as data:
        x=data["x"].astype(float)
        assert list(data["ids"])==ids and x.shape==(5396,128)
    t=pd.read_csv(A/"tsne.csv",float_precision="round_trip")
    assert list(t.sample_id)==ids and t.family.tolist()==[meta[c]["group"] for c in ids]
    assert t.groupby("family").fold.nunique().max()==1
    cols=["sample_id","tsne_x","tsne_y"] + [g["key"] for g in info["geometry"]]
    cols+=["CO2_q_2.5","CO2_q_0.1","CO2_heat_0.1","N2_q_0.9","family","fold","split","n_atoms"]
    params=info["tsne"]
    params.update(random_state=42,perplexity=30,init="pca")
    estimator=TSNE(**params)
    xy=estimator.fit_transform(x)
    assert np.isfinite(xy).all()
    np.testing.assert_array_equal(xy, TSNE(**params).fit_transform(x.copy()))
    t["tsne_x"],t["tsne_y"]=xy.astype(float).T
    t[cols].to_csv(folder/"tsne_coords.csv",index=False)
    reread=pd.read_csv(folder/"tsne_coords.csv",float_precision="round_trip")
    pd.testing.assert_frame_equal(t[cols],reread,check_exact=True)
    with np.load(OUT/"hmof_geometry.npz") as src:
        index={k:i for i,k in enumerate(src["ids"])}
        np.testing.assert_array_equal(src["x"][[index[i] for i in ids]],reread[cols[3:8]].to_numpy())
    draws=readjson(A/"draws.json")
    members=[np.flatnonzero(t.family==k) for k in draws["families"]]
    boot=[np.concatenate([members[j] for j in draw]) for draw in draws["draws"]]
    errors=[]
    for source,target,number in (("probe_folds.csv","probe_metrics.csv",5),("probe_bootstrap.csv","probe_boot.csv",200)):
        frame=pd.read_csv(A/source,float_precision="round_trip")
        assert set(frame.target)==set(info["primary"])
        for k,rows in frame.groupby("target"):
            assert list(rows["fold" if number==5 else "rep"])==list(range(number))
            for r in rows.itertuples():
                idx=np.flatnonzero(t.fold==r.fold) if number==5 else boot[r.rep]
                y,z=t[k].to_numpy()[idx],t["oof_"+k].to_numpy()[idx]
                ok=np.isfinite(y)
                y,z=y[ok],z[ok]
                assert len(y)==r.n
                errors.extend([abs(r.r2-(1-((y-z)**2).sum()/((y-y.mean())**2).sum())),
                               abs(r.pearson_r-np.corrcoef(y,z)[0,1])])
        shutil.copyfile(A/source,folder/target)
    assert max(errors)<1e-10 and len(errors)==2460
    info.update(kl=float(estimator.kl_divergence_),tsne=estimator.get_params(),
        coordinates="CPU, two identical seed 42 projections, exact CSV round trip. Only coordinates supersede original seed 1.",
        inputs={"features":str(A/"frozen_features.npz"),"features_sha256":digest(A/"frozen_features.npz"),
                "probe_source_manifest":digest(A/"SHA256SUMS"),"draws":str(A/"draws.json")},
        probe_seed=1,observed_heat_0_1=int(t["CO2_heat_0.1"].count()),
        verification=dict(readjson(DEST/"s3_check.json"),tsne_replay="seed 42 x2, exact",
                          released_metric_checks=len(errors),max_released_delta=float(max(errors))),
        command="bash scripts/repr_probe_export.sh",source_sha256=digest(__import__("pathlib").Path(__file__)))
    write(folder/"metadata.json",info)
    manifest(folder)


if __name__=="__main__":
    export()
