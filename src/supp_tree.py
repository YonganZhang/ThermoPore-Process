"""14 independent trees with one shared validation-selected iteration for 4B."""
import numpy as np
import lightgbm as lgb
from supp4b import SIZES, OUT, RUN, B, data, write, digest, cohort, NAMES
from harness import emit


def fit(n,meta):
    split,ii,y,spec = data(n)
    folder = RUN/f"lightgbm_{n}"
    folder.mkdir(exist_ok=False)
    write(folder/"split.json",spec)
    with np.load(OUT/"full_arrays.npz") as src:
        # arch_prepare.compact preserves geometry.features desc in stats[:11].
        x = src["x"][ii,:11]
    assert x.shape == (n+400,11)
    va = slice(n,n+200)
    params = dict(random_state=1,n_estimators=300,num_leaves=20,learning_rate=.04,
                  n_jobs=3,verbosity=-1,deterministic=True,force_col_wise=True)
    models, curves = [], []
    for j in range(14):
        t = y[:n,j]
        ok = np.isfinite(t)
        model = lgb.LGBMRegressor(**params)
        kw = {}
        if j<7:
            kw = dict(eval_set=[(x[va],y[va,j])],eval_metric="l1")
        model.fit(x[:n][ok],t[ok],**kw)
        if j<7:
            curves.append(np.array(model.evals_result_["valid_0"]["l1"])/t.astype(float).std())
        models.append(model.booster_)
    values = np.mean(curves,axis=0)
    assert len(values)==300 and np.isfinite(values).all()
    epoch = int(values.argmin())
    pred = []
    for j,m in enumerate(models):
        m.save_model(str(folder/f"tree{j}.txt"),num_iteration=epoch+1)
        pred.append(m.predict(x[n:],num_iteration=epoch+1,num_threads=3))
    z = np.stack(pred,1)
    val = np.mean(abs(z[:200,:7]-y[va,:7])/y[:n,:7].astype(float).std(0))
    np.testing.assert_allclose(val,values[epoch],rtol=1e-6)
    np.savez(folder/"pred.npz",ids=split[2],pred=z[200:],validation=z[:200])
    write(folder/"curve.json",[dict(epoch=i,n=n,val=v) for i,v in enumerate(values)])
    write(folder/"fit.json",dict(seed=1,kind="lightgbm",params=params,version=lgb.__version__,
          epochs=300,epoch=epoch,best_val=values[epoch],val_replay=val,split_sha256=digest(folder/"split.json")))
    print(n,epoch,val)
    return [dict(n_train=n,split=key,sample_id=c,family=meta[c]["group"],cif_sha256=meta[c]["sha256"])
            for key,part in spec["split"].items() for c in part]


if __name__=="__main__":
    m,_,_ = cohort()
    rows = []
    for n in SIZES:
        rows.extend(fit(n,m))
    emit(B/"nested_splits.csv",rows)
