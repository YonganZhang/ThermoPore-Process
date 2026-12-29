"""Offline summary replay. Printed expectations are independent of the input files."""
import csv
import json
import lzma
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import fmean, median

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data_summary"
S = ROOT / "splits"
counts = Counter()


def rows(name, base=D):
    path = base / (name + ".csv")
    with (path.open() if path.exists() else lzma.open(str(path) + ".xz", "rt")) as f:
        return list(csv.DictReader(f))


def check(label, actual, expected):
    if actual != expected:
        raise ValueError(f"{label} got {actual!r}, expected {expected!r}")
    counts[label.split()[0]] += 1


def printed(label, values, expected):
    for i, (v, target) in enumerate(zip(values, expected.split(), strict=True)):
        places = len(target.partition(".")[2])
        check(f"{label} [{i}]", f"{float(v):.{places}f}" if v != "" else "-", target)


def memberships():
    db = {r["id"]: r for r in rows("splits", S)}
    with lzma.open(S / "cohort.json.xz") as f:
        cohort = json.load(f)
    sub = json.loads((S / "matched_4b.json").read_text())

    def distinct(key, partitions, sizes):
        groups = []
        for ids in partitions:
            group = {db[i]["group"] for i in ids}
            groups.append((set(ids), group, {h for i in ids for h in db[i]["sha256"].split("|") if h}))
            check("S2a unique " + key, len(ids), len(set(ids)))
        for a, b in combinations(groups, 2):
            check("S2a overlap " + key, [len(x & y) for x, y in zip(a, b)], [0, 0, 0])
        check("S2a " + key, tuple(sum(len(g[i]) for g in groups) for i in (0, 1)), sizes)

    for k, n, f in [("independent",97862,9), ("val",200,1), ("test",200,12)]:
        distinct(k, [cohort[k]], (n,f))
    distinct("hMOF", [cohort[k] for k in ("independent","val","test")], (98262,22))
    distinct("4B", [sub["independent"]], (4996,3))
    check("S2a matched", set(sub["independent"]) < set(cohort["independent"]) and
          all(sub[k] == cohort[k] for k in ["val","test"]), True)
    folds = json.loads((S / "folds.json").read_text())
    for k, sizes in [("c3h6c3h8coremof",(1083,593)), ("ch4n2",(3039,1983))]:
        check("S2a folds", len(folds[k]), 5)
        distinct(k, folds[k], sizes)
        check("S2a cohort", set().union(*map(set, folds[k])) == set(cohort[k]), True)
    blind = {r["id"] for r in rows("blind_ids", S)}
    for hm, sizes in [(True,(12,8)), (False,(265,228))]:
        distinct("held out", [[i for i in blind if i.startswith("hMOF-") == hm]], sizes)
    for k in ["id","group","sha256"]:
        def union(ids):
            return {x for i in ids for x in db[i][k].split("|") if x}
        check("S2a reserve " + k, len(union(blind) & union(db.keys()-blind)), 0)
    check("S2a transfer", Counter(r["dataset"] for r in rows("cross_family_folds", S)),
          {"cof":6973,"ppn":6926,"zeolite":7000})
    labels = rows("blind_277_label_availability")
    check("S2a finite", sum(int(r["finite_rows"]) for r in labels if r["scored"]=="1"), 450)
    check("S2a C3", sum(int(r["finite_rows"]) for r in labels if r["dataset"].startswith("c3")), 0)
    cross = defaultdict(dict)
    for r in rows("replay/si_metrics"):
        cross[r["dataset"],r["panel"],r["metric"]][r["model"]] = float(r["value"])
    check("S2a transfer metrics",len(cross),32)
    for other, wins in [("lightgbm",29),("lightgbm_lj",19)]:
        check("S2a transfer wins "+other,sum((v["unified"]-v[other])*(1 if k[-1]=="r2" else -1)>0
              for k,v in cross.items()),wins)
    return cohort


def adsorption(cohort):
    core = rows("replay/core")
    targets = defaultdict(list)
    curves = defaultdict(dict)
    for r in core:
        t = r["target"]
        targets[t].append(r)
        if t != "S_inf":
            curves[r["sample_id"]][t] = r
    check("S1a complete", sum(len(c)==6 for c in curves.values()), 3024)
    for task in ["ch4n2","c3h6c3h8coremof"]:
        check("S1a aligned "+task, {r["sample_id"] for r in core if r["task"]==task}==set(cohort[task]), True)
    for mod, scores, bad, r2 in [
        ("spb_multi","0.249 0.139 0.0286",9,"0.654846"),
        ("geo","0.183 0.143 0.0333",0,"0.758924"),
        ("lightgbm","0.215 0.231 0.0421",3,None),
        ("phys_seed1",None,0,"0.969127"),
        ("unified_seed1","0.0422 0.0549 0.0143",0,"0.971034"),
        ("unified_ensemble","0.0414 0.0538 0.0141",0,None)]:
        maes, r2s = [], []
        for prefix in ["S_inf","CH4","N2"]:
            errors, coeffs = [], []
            for t, block in targets.items():
                if not t.startswith(prefix):
                    continue
                y, pred = np.array([[float(r["truth"]),float(r[mod])] for r in block]).T
                errors.append(np.abs(y-pred).mean())
                coeffs.append(1 - ((y-pred)**2).sum()/((y-y.mean())**2).sum())
            maes.append(fmean(errors))
            r2s.append(fmean(coeffs))
        if scores:
            printed("S1a "+mod, maes, scores)
        if r2:
            printed("Fig2 R2 "+mod, [fmean(r2s)], r2)
        if mod != "unified_ensemble":
            for gas, mae in zip(["C3","CH4","N2"], maes):
                ref = next(r for r in rows("replay/core_12") if r["gas"]==gas and r["metric"]=="mae")
                check("Fig3 "+mod+gas, math.isclose(mae,float(ref[mod]),abs_tol=1e-10), True)
        invalid = 0
        for c in curves.values():
            if len(c)==6:
                q = [float(c[key][mod]) for key in sorted(c)]
                invalid += int(min(q)<0 or any(q[i]>q[i+1] for i in (0,1,3,4)))
        check("S1a curve "+mod, invalid, bad)
    hm = rows("replay/hmof")
    check("S1a hMOF IDs", {r["sample_id"] for r in hm}==set(cohort["test"]), True)
    for mod, size, scores, bad in [
        ("spb_multi",4996,"0.315 0.0330 1.69 1.27",58),
        ("unified",4996,"0.276 0.0269 1.94 0.939",0),
        ("unified",97862,"0.223 0.0274 1.34 0.620",0),
        ("lightgbm",97862,"0.585 0.0463",2)]:
        ref = next(r for r in rows("data_scaling_metrics") if r["model"]==mod and int(r["n_train"])==size)
        check("S1a violations "+mod, int(ref["raw_violations"]), bad)
        name = mod+"_"+str(size) if mod=="unified" else mod
        vals = []
        for gas in ["CO2_q","N2_q","CO2_heat","N2_heat"][:len(scores.split())]:
            val = float(ref[gas+"_mae"])
            if mod!="lightgbm":
                use = [r for r in hm if r["task"].startswith(gas+"_") and r["truth"]]
                val = fmean(abs(float(r[name])-float(r["truth"])) for r in use)
                check("Fig2 matched "+name+gas, math.isclose(val,float(ref[gas+"_mae"]),abs_tol=1e-7), True)
            vals.append(val)
        printed("S1a "+name, vals, scores)
    errs = rows("replay/scored_errors")
    met = rows("blind_277_metrics")
    check("S2a labeled", {key:max(int(r["n_ids"]) for r in met if r["dataset"]==key)
                           for key in ["hmof","core"]}, {"hmof":12,"core":17})
    for mod, names, expected in [
        ("spb_multi","CO2_q N2_q CH4_loading N2_loading CO2_heat N2_heat","0.598 0.0560 0.160 0.0269 2.61 1.55"),
        ("lightgbm","CO2_q N2_q CH4_loading N2_loading","0.438 0.0642 0.273 0.0393"),
        ("unified_4996","CO2_q N2_q CO2_heat N2_heat","0.326 0.0311 1.97 0.967"),
        ("unified_97862","CO2_q N2_q CO2_heat N2_heat","0.180 0.0261 1.57 0.356"),
        ("unified","CH4_loading N2_loading","0.0671 0.0176"),
        ("unified_ensemble","CH4_loading N2_loading","0.0588 0.0175")]:
        vals = []
        for panel in names.split():
            by = defaultdict(list)
            for r in errs:
                if r["panel"]==panel and r["model"]==mod:
                    by[r["task"]].append(float(r["abs_error"]))
            val = fmean(map(fmean,by.values()))
            ref = next(r for r in met if r["panel"]==panel and r["model"]==mod and
                       r["target"]=="macro" and r["metric"]=="mae")
            check("Fig2 scored "+panel, math.isclose(val,float(ref["value"]),abs_tol=1e-9), True)
            vals.append(val)
        printed("S1a scored "+mod, vals, expected)
    comp = [r for r in rows("blind_277_comparison_counts") if r["reference"]=="spb_multi"
            and r["candidate"] in ("unified_97862","unified_ensemble")]
    check("S1a comparisons", [sum(int(r[k]) for r in comp) for k in
          ["comparisons","gain_positive","ci_above_zero"]], [24,24,19])
    violations = rows("blind_277_violations")
    check("S1a joint rows",sum(r["scope"]=="all" and r["panel"]=="joint" for r in violations),13)
    for r in violations:
        if r["scope"]=="all" and r["panel"]=="joint":
            expected = {"lightgbm":1 if r["dataset"]=="core" else 2, "spb_multi":2}
            check("S1a joint "+r["model"],int(r["bad"]),expected.get(r["model"],0))


def process():
    gas = rows("downstream_cbm_unified/process")
    coal = rows("replay/unified_97862_process")
    coal += [r for r in rows("replay/unified_4996_process") if r["model"]=="unified_4996"]
    scored = rows("replay/scored_process")
    common, clean = [set.intersection(*[
        {r["id"] for r in rows(f"replay/unified_{size}_membership") if r[key]=="True"}
        for size in (4996,97862)]) for key in ("common","raw_clean")]
    check("S2b clean subset", clean < common, True)
    panels = {
        "cbm": (gas, 40, 37, {
            "spb_multi":"0.98 6.61 0.0315 95.0", "pore":"0.91 5.36 0.0271 92.5",
            "lightgbm":"1.09 13.98 0.0719 97.5","phys":"0.85 3.36 0.0181 100.0",
            "unified":"0.77 3.87 0.0204 100.0"}),
        "common": ([r for r in coal if r["id"] in common],198,None,{
            "spb_multi":"10.69 4.92 409.4 225.5 94.9","unified_4996":"7.52 4.90 87.9 51.6 89.4",
            "unified_97862":"4.66 3.86 54.3 34.1 94.4"}),
        "clean": ([r for r in coal if r["id"] in clean],142,None,{
            "spb_multi":"3.94 5.31 38.2 19.8 93.0","unified_4996":"3.94 5.03 34.2 17.6 85.2",
            "unified_97862":"2.99 3.93 24.1 12.4 92.3"}),
        "blind_coal": ([r for r in scored if r["phase"]=="predicted_heat" or
                        (r["phase"]=="uptake" and r["model"]=="oracle")],8,6,{
            "spb_multi":"2.32 9.12 14.7 6.33 6","unified_4996":"1.72 0.80 8.17 0.83 8",
            "unified_97862":"1.79 0.77 7.12 0.69 7"}),
        "blind_cbm": ([r for r in scored if r["phase"]=="cbm"],15,15,{
            "spb_multi":"1.61 6.09 0.0772","lightgbm":"2.29 9.44 0.175",
            "phys":"1.11 2.06 0.0268","unified":"1.14 1.82 0.0189"})}
    for panel, (data,n,nfam,models) in panels.items():
        cbm = panel.endswith("cbm")
        def passed(r):
            return float(r["purity"]) >= (90 if cbm else 95) and float(r["recovery"]) >= 90
        ledger = {(r["model"],r["id"]):r for r in data if r["valid"]=="True"}
        ids = sorted(i for m,i in ledger if m=="oracle")
        check("S2b oracle "+panel,len(ids),n)
        check("S2b unique "+panel,len(ledger),len(data))
        if nfam:
            check("S2b families "+panel,len({r.get("family",r.get("group")) for r in data}),nfam)
            check("S2b passing "+panel,sum(passed(ledger["oracle",i]) for i in ids),
                  {"cbm":2,"blind_coal":3,"blind_cbm":0}[panel])
        errors = {}
        for mod, target in models.items():
            pairs = [(ledger[mod,i],ledger["oracle",i]) for i in ids]
            fields = ["purity","recovery","work"] + ([] if cbm else ["usd_t_30"])
            residuals = [[abs(float(a[k])-float(b[k])) for a,b in pairs] for k in fields]
            values = list(map(fmean,residuals))
            errors[mod] = values.copy()
            correct = sum(passed(a)==passed(b) for a,b in pairs)
            if panel!="blind_cbm":
                values.append(correct if panel=="blind_coal" else 100*correct/n)
            printed("S2b "+panel+" "+mod,values,target)
            if panel=="blind_coal":
                chosen = min(
                    [(float(a["work"]),float(b["work"])) for a,b in pairs if passed(a)])[1]
                best = min(float(b["work"]) for a,b in pairs if passed(b))
                printed("Fig6 regret "+mod,[chosen-best],"13.7" if mod=="spb_multi" else "0.0")
            if panel in ("common","clean") and mod in ("spb_multi","unified_97862"):
                printed("Fig6 median "+panel+mod,[median(residuals[2])],
                        {198:{"spb_multi":"20.5","unified_97862":"22.3"},
                         142:{"spb_multi":"9.70","unified_97862":"9.30"}}[n][mod])
        if panel=="cbm":
            printed("Fig6 improvement", [100*(1-u/s) for u,s in
                    zip(errors["unified"],errors["spb_multi"])],"21.8 41.5 35.2")
        if panel=="common":
            printed("Fig6 improvement", [100*(1-u/s) for u,s in
                    zip(errors["unified_97862"][2:],errors["spb_multi"][2:])],"86.7 84.9")


def winners():
    td = {r["id"]:float(r["0"]) for r in rows("replay/tsd") if r["0"]}
    refs = {
        "hMOF-5032952":"C140H24F48N4O34Zn8 9.75 11.25 0.822 4151 570 222.4 - 0.06",
        "hMOF-5032614":"C132H32F48N4O34Zn8 8.25 9.75 0.770 4081 620 241.9 - 4.51",
        "hMOF-5017303":"C84H60N24O26Zn8 6.75 8.25 0.717 4103 627 244.7 - 1.52",
        "hMOF-5027999":"C168H72N12O50Zn8 10.25 14.25 0.898 5555 353 137.6 - -",
        "IXURID_clean":"C52H34N8O16Zn4 3.75 5.48 0.560 1087 1151 448.7 346.9 23.3",
        "XILLEL_clean":"C960H768N384Zn48 5.28 7.63 0.586 1421 989 385.6 372.7 1.25",
        "MAFMAK01_clean":"C20H12N6O8Zn3 4.03 5.31 0.626 1351 1098 428.4 418.9 -",
        "BEPROF_clean":"C144H84N12Ni6O26 5.52 7.99 0.689 3017 730 284.7 429.7 -"}
    data = rows("winner_characterization/winners_properties")
    check("S3 IDs", sorted(r["id"] for r in data), sorted(refs))
    for r in data:
        mid = r["id"]
        formula, scores = refs[mid].split(" ",1)
        check("S3 formula "+mid,r["formula_cell"],formula)
        check("S3 packing "+mid,math.isclose(float(r["bed_kg_m3"]),.39*float(r["crystal_kg_m3"])),True)
        if r["Td_C"]:
            check("S3 temperature "+mid,math.isclose(td[mid],float(r["Td_C"])),True)
        values = [r[k] for k in "pld_A lcd_A void_fraction surface_area_m2g crystal_kg_m3 bed_kg_m3 Td_C".split()]
        values.append(100*float(r["fit_relative_rmse"]) if r["fit_relative_rmse"] else "")
        printed("S3 "+mid,values,scores)
    front = [r for r in rows("coal_vsa_pareto_front") if r["hit"]==r["valid"]=="True"]
    points = {}
    for mid, target in [("13X","96.6 90.8 122.9 124.3 16.19 20.13 24.07 2.56"),
                        ("CALF-20","97.0 90.3 126.4 127.6 15.82 18.05 20.27 2.31"),
                        ("hMOF-5032952","97.6 90.6 114.1 114.8 14.05 15.49 16.93 2.32")]:
        opt = {k:min((r for r in front if r["id"]==mid),key=lambda r:float(r[k]))
               for k in ["work","cost10","cost30","cost50"]}
        c = opt["cost30"]
        vals = [c["purity"],c["recovery"],opt["work"]["work"],c["work"],c["cost10"],
                c["cost30"],c["cost50"],c["productivity"]]
        printed("T1 "+mid,vals,target)
        points[mid] = list(map(float,vals))
    for mid, target in [("13X","7.2 13.2 29.6"),("CALF-20","9.7 11.2 16.5")]:
        gains = [100*(1-a/b) for a,b in zip(points["hMOF-5032952"],points[mid])]
        printed("T1 savings "+mid,[gains[i] for i in [2,4,6]],target)
        if mid=="13X":
            printed("Fig5 min-cost",[gains[3],gains[5]],"7.6 23")
    static = rows("replay/static")
    check("T1 endpoints", sorted(v["P_low_bar"] for v in static), ["0.024","0.05"])
    for r in static:
        printed("T1 vacuum "+r["P_low_bar"],[r[k] for k in ("purity_pct","recovery_pct","kWh_t_CO2")],
                {"0.05":"71.0 53.9 415.5","0.024":"73.2 79.3 484.5"}[r["P_low_bar"]])
    for mid, target in [("IXURID","95.3 99.99 0.311 346.9"),("XILLEL","91.4 99.99 0.312 372.7"),
                        ("DIWNAA","84.7 71.6 0.433 502.6")]:
        r, = [r for r in rows("gas_mesh") if r["id"]==mid+"_clean" and r["cells"]=="80"
              and r["heat"]=="18" and r["valid"]=="True"]
        printed("T1 "+mid,[r["purity"],r["recovery"],r["work"],td[r["id"]]],target)
    pairs = {r["id"]:(float(r["2"]),float(r["6"])) for r in rows("replay/c3")
             if r["2"] and r["6"] and float(r["2"])>0 and float(r["6"])>0}
    for mid, target in [("MAFMAK01","1.94 1.67"),("BEPROF","1.54 1.86"),
                        ("FIJZEE","0.91 3.01"),("SUSZIQ","1.01 2.88")]:
        printed("T1 "+mid,pairs[mid+"_clean"],target)
    for stable, expected in [(False,(1690,131)),(True,(344,31))]:
        z = [v for i,v in pairs.items() if not stable or td.get(i,0)>=300]
        check("Fig5 C3",(len(z),sum((a-1)*(b-1)<0 for a,b in z)),expected)
    check("Fig5 forward",sum(a<1<b for a,b in pairs.values()),123)
    h2 = [r for r in rows("replay/h2") if r["valid"]=="True"]
    check("Fig5 usable",len(h2),131385)
    retention = {r["id"]:float(r["g_L_2bar"]) for r in rows("replay/h2_retention")}
    delivered = []
    for field, mid, target in [("usable_g_L","hMOF-5027999","12.0 50.1"),
                               ("g_L_100bar","hMOF-5030110","35.6 38.4")]:
        best = max(h2,key=lambda r:float(r[field]))
        check("T1 winner",best["id"],mid)
        high,low = float(best["g_L_100bar"]),retention[mid]
        delivered.append(high-low)
        printed("T1 "+mid,[100*low/high,high-low],target)
    printed("Fig5 gain",[100*(delivered[0]/delivered[1]-1)],"30.5")


def figures():
    with np.load(D/"replay/mix_joined.npz", allow_pickle=False) as mix:
        y, pred = mix["y"], mix["pred"]
        check("Fig3 panel", y.shape,(200,6))
        printed("Fig3 direct", np.nanmean(abs(y-pred).reshape(-1,2,3),axis=(0,2)), "0.289 0.267")
    full = json.loads((D/"replay/mixture_pressure.json").read_text())["clean_nonblind"]
    check("S2a mixture",full["complete"],133873)
    interp = full["interp_5bar"]["component_5bar"]
    printed("Fig3 interpolation",[interp[k]["mae"] for k in ("Xe","Kr")],"0.173 0.170")
    eq = json.loads((D/"equilibrium_disconnect.json").read_text())
    for key, target in [("PSA","0.96 6.6 70"),("methane","0.95 6.5 42"),
                        ("hydrogen","0.88 15.1 0"),("flue","0.66 24.9 4")]:
        r, = [r for r in eq["rows"] if r["window"]==key]
        printed("Fig4 "+key,[r["spearman"],50*(1-r["kendall"]),2*r["overlap50"]],target)
    fixed = json.loads((D/"fixed_bed_disconnect.json").read_text())
    for case, var, target in [("coal_15_4600_2400","static_point","-0.14 54.6 10"),
                              ("coal_15_4600_2400","working","-0.22 58.7 10"),
                              ("cbm","static_high","-0.69 75.4 0"),("cbm","working","-0.86 84.1 10")]:
        r, = [r for r in fixed[case]["static_disconnect"] if r["score"]==var]
        printed("Fig4 "+case+var,[r["spearman"],100*r["discordant"]/r["comparable"],10*r["top10_overlap"]],target)
    coal = rows("replay/rank_coal_15_4600_2400")
    check("Fig4 feasibility",(len(coal),sum(r["meets_target"]=="True" for r in coal)),(93,10))
    bins = []
    for low in range(15,55,5):
        sub = [r for r in coal if low<=float(r["heat_measured"])<low+5]
        bins.append((sum(r["meets_target"]=="True" for r in sub),len(sub)))
    check("Fig4 heat bins",bins,[(0,5),(4,16),(4,10),(1,17),(0,29),(1,8),(0,4),(0,4)])
    for mid, boundary in [("hMOF-5032614",38),("hMOF-5032952",27)]:
        hits = [float(r["heat"]) for r in rows("heat_boundary") if r["id"]==mid and r["hit"]=="True"]
        check("Fig4 heat "+mid,max(hits),boundary)


def extensions():
    """Recompute development results without the training or process environments."""
    from scipy.stats import spearmanr

    def near(label, actual, expected):
        if not np.allclose(actual, expected, rtol=1e-8, atol=1e-9):
            raise ValueError(f"{label} expected {expected}, got {actual}")
        counts[label.split()[0]] += 1

    def array(records, cols):
        return np.array([[float(r[c]) for c in cols.split()] for r in records])

    coal = rows("spbnet_repaired/process")
    pairs = {(r["id"],r["model"]):r for r in coal}
    ids = sorted(i for i,m in pairs if m=="oracle")
    clean = [i for i in ids if pairs[i,"spb_multi"]["raw_clean"]=="True"]
    bad = [(i,m) for (i,m),r in pairs.items() if r["valid"]!="True"]
    check("Repair anomaly",bad,[("hMOF-5012163","SpbNet-6Site")])
    check("Repair dimensions",(len(pairs),len(coal),len(ids),len(clean)),(1188,1188,198,142))
    check("Repair grid",{r["cells"] for r in coal},{"40"})
    diag = rows("spbnet_repaired/projection_diagnostics")
    check("Repair fit flags",(len(diag),sum(r["dsl_converged"]=="False" for r in diag),
          sum(r["six_converged"]=="True" for r in diag)),(396,53,198))
    for model in ("SpbNet-Iso","SpbNet-6Site"):
        corrected = [pairs[i,model] for i in ids]
        near("Repair heats",array(corrected,"CO2_heat N2_heat"),
             array([pairs[i,"spb_multi"] for i in ids],"CO2_heat N2_heat"))
        for gas in ("CO2","N2"):
            fields = " ".join(k for k in coal[0] if k.startswith(gas+"_q_"))
            q = array(corrected,fields)
            check("Repair monotone",bool(np.all(q>0) and np.all(np.diff(q,axis=1)>=-1e-12)),True)
    groups = dict(locked_raw=ids,strict_valid=[i for i in ids if i!=bad[0][0]],
                  raw_clean=clean,raw_anomaly=[i for i in ids if i not in clean])
    metrics = rows("spbnet_repaired/metrics")
    classification = rows("spbnet_repaired/classification")
    check("Repair sizes",(len(metrics),len(classification)),(80,20))
    for row in metrics:
        group = groups[row["sample"]]
        key = row["metric"]
        err = np.array([float(pairs[i,row["model"]][key])-float(pairs[i,"oracle"][key]) for i in group])
        near("Repair errors",[len(err),np.mean(abs(err)),np.median(abs(err)),err.mean(),np.sqrt(np.mean(err**2))],
             array([row],"n mae medae bias rmse")[0])
    for row in classification:
        def hit(i,m):
            return float(pairs[i,m]["purity"])>=95 and float(pairs[i,m]["recovery"])>=90
        near("Repair classification",fmean(hit(i,row["model"])==hit(i,"oracle") for i in groups[row["sample"]]),
             float(row["accuracy"]))
    for group,expected in [("locked_raw","409.436 378.029 93.681 87.888 54.250"),
                           ("strict_valid","411.351 379.785 93.966 88.154 54.343"),
                           ("raw_clean","38.184 38.184 32.822 34.238 24.127")]:
        work = {r["model"]:r["mae"] for r in metrics if r["sample"]==group and r["metric"]=="work"}
        printed("Repair "+group,[work[m] for m in ("spb_multi","SpbNet-Iso","SpbNet-6Site","unified_4996","unified_97862")],expected)

    costs = rows("tea_breakeven/material_specific_cost")
    roots = rows("tea_breakeven/breakeven")
    savings = rows("tea_breakeven/savings_matrix")
    check("Prices dimensions",(len(costs),len(roots),len(savings)),(57,30,270))
    winner = "hMOF-5032952"
    index = {(r["id"],r["price_USD_kg"],r["electricity_USD_kWh"]):float(r["usd_t"]) for r in costs}
    near("Prices total",array(costs,"usd_t").ravel(),array(costs,"capital fixed inventory power").sum(1))
    near("Prices energy",array(costs,"power").ravel(),array(costs,"electricity_USD_kWh work_kWh_t").prod(1))
    for r in roots+savings:
        e = r["electricity_USD_kWh"]
        ref = index[r["reference"],r["reference_USD_kg"],e]
        near("Prices comparator",float(r["reference_USD_t"]),ref)
        if "breakeven_USD_kg" in r:
            slope = index[winner,"2",e]-index[winner,"1",e]
            near("Prices crossing",1+(ref-index[winner,"1",e])/slope,float(r["breakeven_USD_kg"]))
        else:
            value = index[winner,r["winner_USD_kg"],e]
            near("Prices savings",[value,ref-value,100*(1-value/ref)],array([r],"winner_USD_t saving_USD_t saving_pct")[0])
    printed("Prices 13X",[r["breakeven_USD_kg"] for r in roots if r["reference"]=="13X"
                           and r["reference_USD_kg"] in ("2","5")],"12.567 20.777 17.071 25.644 21.576 30.148")

    ledger = rows("bed_engineering_ledger")
    check("Beds points",len(ledger),9)
    for r in ledger:
        near("Beds cycle",array([r],"ads_s blow_s evac_s repress_s").sum(),float(r["cycle_s"]))
        near("Beds density",float(r["rho_bed"]),float(r["rho_particle"])*(1-float(r["eps_bed"])))
        if r["rho_crystal"]:
            near("Beds packing",float(r["rho_bed"]),.39*float(r["rho_crystal"]))
        if r["optimum"].startswith("PVSA"):
            near("Beds pressure",array([r],"PH_bar PI_bar PL_bar"),[10,1.9,.1])
    sweep = rows("cbm_heat_sensitivity/sensitivity")
    check("Beds cases",len(sweep),12)
    dual = Counter()
    for r in sweep:
        p,y = float(r["purity"]),float(r["recovery"])
        ok = max(p,y)<=100 and max(array([r],"external internal mb")[0])<.01 and r["css"]=="True"
        check("Beds physical",ok,r["valid"]=="True")
        passed = ok and min(p,y)>=90
        check("Beds dual",passed,r["dual90"]=="True")
        dual[r["id"]] += int(passed)
    check("Beds dual hits",dict(dual),{"IXURID_clean":4,"XILLEL_clean":2,"DIWNAA_clean":0})
    printed("Beds overshoot",[max(float(r["recovery"]) for r in sweep)],"100.00191")

    pred = rows("cryo_h2_transfer/predictions")
    scores = rows("cryo_h2_transfer/metrics")
    check("H2 counts",(len(pred),len(scores)),(2000,20))
    with lzma.open(S / "cohort.json.xz") as f:
        evaluation = set(json.load(f)["test"])
    for r in scores:
        group = [v for v in pred if v["model"]==r["model"] and
                 (r["sample"]=="all" or v["reference_valid"]=="True")]
        if r["sample"]=="all":
            check("H2 membership",{v["id"] for v in group},evaluation)
        check("H2 subset",len(group),200 if r["sample"]=="all" else 196)
        hi,lo,usable,ret = array(group,"q100_pred q2_pred usable_pred retained_fraction_pred").T
        near("H2 definitions",[hi-lo,lo/hi],[usable,ret])
        check("H2 physical",(int(np.sum((hi<lo)|(lo<=0))),int(r["violations"])),(0,0))
        for key in ("q100","q2","usable","retained_fraction"):
            y,z = array(group,key+"_true "+key+"_pred").T
            near("H2 error",[abs(y-z).mean(),1-((y-z)**2).sum()/((y-y.mean())**2).sum()],
                 [float(r[key+"_mae"]),float(r[key+"_r2"])])
        y = array(group,"usable_true").ravel()
        near("H2 correlation",spearmanr(y,usable).statistic,float(r["rho_usable"]))
        for k in (10,20):
            top = np.argsort(-y,kind="stable")[:k]
            selected = np.argsort(-usable,kind="stable")[:k]
            check("H2 hits",len(set(top)&set(selected)),int(r[f"hits_top{k}"]))
            near("H2 top",spearmanr(y[top],usable[top]).statistic,float(r[f"rho_true_top{k}"]))
    errors = {r["model"]:r["usable_mae"] for r in scores if r["sample"]=="all"}
    printed("H2 usable",[errors[m] for m in ("Unified_4996","LightGBM_4996","Unified_97862",
            "LightGBM_97862","descriptor_only_97862")],"2.0685 2.3287 2.1078 2.0167 1.8751")


def main():
    counts.clear()
    adsorption(memberships())
    process()
    winners()
    figures()
    extensions()
    for label, n in sorted(counts.items()):
        print(f"PASS {label} ({n} checks)")
    print(f"PASS {sum(counts.values())} summary checks. No training or new blind evaluation.")


if __name__ == "__main__":
    main()
