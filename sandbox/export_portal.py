"""Rebuild the browser dataset from public aggregates and the curl replay."""
import csv
import json
import lzma
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/"data_summary"
out=ROOT/"docs/data"
out.mkdir(exist_ok=True,parents=True)


def read(key):
    p=D/(key+".csv")
    with (p.open() if p.exists() else lzma.open(str(p)+".xz","rt")) as f:
        yield from csv.DictReader(f)


def values(r,fields):
    return [float(r[k]) for k in fields.split()]


m="hMOF-5032952"
heat={}
for i in [m,"hMOF-5032614"]:
    rank=next(r for r in read("replay/rank_coal_15_4600_2400") if r["id"]==i)
    heat[i]=dict(rank=values(rank,"rank_static_high rank_work_feasible"))
    for label,path in [("sweep","heat_sensitivity"),("edge","heat_boundary")]:
        heat[i][label]=sorted(values(r,"heat recovery work purity") for r in read(path)
                              if r["id"]==i and r["valid"]=="True")
    assert len(heat[i]["sweep"])==10 and len(heat[i]["edge"])==3

# For a fixed design the electricity and sorbent terms are affine.
front=defaultdict(list)
for r in read("coal_vsa_pareto_front"):
    if r["id"] in (m,"13X","CALF-20") and r["cells"]=="80" and r["valid"]==r["hit"]=="True":
        a,c,w=values(r,"cost10 cost50 work")
        b=(c-a)/40
        front[r["id"]].append([a-10*b-.08*w,b,w])
roots=list(read("tea_breakeven/breakeven"))
for r in roots:
    p,e,t=values(r,"reference_USD_kg electricity_USD_kWh breakeven_USD_kg")
    cost=min(a+b*p+e*w for a,b,w in front[r["reference"]])
    assert abs(cost-float(r["reference_USD_t"]))<1e-8
    assert abs(t-max((cost-a-e*w)/b for a,b,w in front[m]))<1e-8
savings=next(r for r in read("coal_vsa_savings") if r["id"]==m and r["objective"]=="work")
repair={s:{r["model"]:float(r["mae"]) for r in read("spbnet_repaired/metrics")
           if r["sample"]==s and r["metric"]=="work"} for s in ("locked_raw","strict_valid","raw_clean")}
cbm={r["id"]:int(r["dual90"]) for r in read("cbm_heat_sensitivity/stability")}
pairs=[values(r,"2 6") for r in read("replay/c3") if r["2"] and r["6"] and min(values(r,"2 6"))>0]
h2={r["model"]:float(r["usable_mae"]) for r in read("cryo_h2_transfer/metrics") if r["sample"]=="all"}
with lzma.open(ROOT/"splits/cross_family_folds.csv.xz","rt") as f:
    counts=Counter(r["dataset"] for r in csv.DictReader(f))
scores=defaultdict(dict)
for r in read("replay/si_metrics"):
    scores[r["dataset"],r["panel"],r["metric"]][r["model"]]=float(r["value"])
wins=[sum((v["unified"]-v[k])*(1 if key[2]=="r2" else -1)>0 for key,v in scores.items())
      for k in ("lightgbm","lightgbm_lj")]
blind=Counter()
for r in read("blind_277_violations"):
    if r["panel"]=="joint" and r["model"] in ("unified_97862","unified_ensemble"):
        blind[r["scope"]]+=int(r["n"])
        assert int(r["bad"])==0
for r in read("blind_277_comparison_counts"):
    if r["reference"]=="spb_multi" and r["candidate"] in ("unified_97862","unified_ensemble"):
        for k in ("gain_positive","ci_above_zero"):blind[k]+=int(r[k])
assert list(sorted(blind.values()))==[19,24,29,277]
receipt=json.loads((ROOT/"sandbox/curl_verification_receipt.json").read_text())
curves=[r["response"] for r in receipt["transactions"]]
assert len(curves)==9
data=dict(heat=heat,front=front,savings=values(savings,"value 13X_saving_pct CALF-20_saving_pct"),
          repair=repair,cbm=cbm,c3=[len(pairs),sum((a-1)*(b-1)<0 for a,b in pairs)],
          h2=h2,counts=counts,wins=wins,blind=blind,curves=curves)
payload=json.dumps(data,separators=(",",":"),allow_nan=False)
(out/"portal_data.json").write_text(payload+"\n")
(out/"offline.js").write_text("window.portalData="+payload+";\n")
