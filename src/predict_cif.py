"""CPU inference for a single ordered periodic crystal. No upstream datasets."""
import argparse
import csv
import hashlib
import io
import json
import math
import sys
import tarfile
from pathlib import Path

import torch
from arch_net import pure, R
from arch_unified import Unified
from cif_geometry import FIELDS, geometry_from_structure, parse_structure
from cif_features import inputs


def load_checkpoint(path, size):
    if path.is_dir():
        path = path / f"unified_{size}/best.pt"
    raw = path.read_bytes()
    if path.name.endswith(".tar.gz"):
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
            rel = f"unified_{size}/best.pt"
            hashes = {f: h for h, f in (line.split("  ", 1) for line in
                      archive.extractfile("weights/SHA256SUMS").read().decode().splitlines())}
            raw = archive.extractfile("weights/" + rel).read()
            if hashlib.sha256(raw).hexdigest() != hashes[rel]:
                raise ValueError("Corrupt checkpoint")
    ck = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if ck.get("size") not in (4996, 97862) or ck.get("seed") != 1:
        raise ValueError("Expected a seed-1 Unified pure-gas checkpoint")
    model = Unified(171)
    model.load_state_dict(ck["state"], strict=True)
    return model.eval(), ck["size"], hashlib.sha256(raw).hexdigest()


@torch.inference_mode()
def predict(cif, weights, pressures, temperature=298., geometry=None, size=97862):
    if not pressures or not all(math.isfinite(p) and p >= 0 for p in pressures):
        raise ValueError("Supply finite, nonnegative pressures in bar")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive in K")
    raw = cif.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    atoms = parse_structure(raw)
    if geometry:
        values = json.loads(geometry.read_bytes())
        if values.get("cif_sha256") != digest:
            raise ValueError("Geometry sidecar does not match CIF SHA-256")
        origin = "supplied_geometry"
    else:
        values = geometry_from_structure(atoms)
        origin = "pyzeo_point_void_N2_surface"
    geo = [float(values[k]) for k in FIELDS]
    if not all(math.isfinite(v) and v >= 0 for v in geo) or geo[2] > 1 or geo[0] > geo[1]:
        raise ValueError("Invalid geometry values")
    net, budget, sha = load_checkpoint(weights, size)
    _, params = net(*inputs(atoms, geo), details=True)
    a, b, h = [v.double() for v in params]
    pressure = torch.tensor(pressures, dtype=torch.float64)
    delta = 1/temperature - 1/298.
    q, heat = pure(a, b, h, pressure, delta)
    if not torch.isfinite(q + heat).all() or (heat <= 0).any():
        raise ValueError("Nonfinite prediction or temperature outside numerical range")
    result = dict(cif_sha256=digest, checkpoint_sha256=sha, n_train=budget,
                  geometry_source=origin, geometry=dict(zip(FIELDS, geo)), temperature_K=temperature,
                  reference_K=298., R_kJ_mol_K=R, pressure_bar=pressures, gases={})
    if "geometry_jitter_A" in values and not geometry:
        result["geometry_jitter_A"] = values["geometry_jitter_A"]
        result["geometry_source"] += "_verified_jitter"
    for j, gas in enumerate(("CO2", "N2")):
        result["gases"][gas] = dict(a_mol_kg=a[0,j].tolist(), b_ref_per_bar=b[0,j].tolist(),
                                    h_kJ_mol=h[0,j].tolist(), uptake_mol_kg=q[0,j].tolist(),
                                    Qst_kJ_mol=heat[0,j].tolist())
    return result


def modern(weights):
    if weights.is_dir():
        return (weights / "h2/97862/best.pt").is_file()
    if weights.name.endswith(".tar.gz") and weights.is_file():
        with tarfile.open(weights, "r:gz") as tf:
            return "weights/h2/97862/best.pt" in tf.getnames()
    return False


@torch.inference_mode()
def storage_and_mix(atoms, weights, size, geo, pressures, task, seeds):
    from core_inference import checkpoints
    from arch_net import PoreCavNet, binary
    from h2_model import Hydrogen
    x,n,e,g = inputs(atoms, geo)
    out = {}
    if task in ("h2","all"):
        enc,head = f"unified_{size}/best.pt",f"h2/{size}/best.pt"
        ck, hashes = checkpoints(weights,[enc,head])
        if (ck[head]["task"],ck[head]["mode"],ck[head]["n_train"],ck[head]["encoder_sha256"]) != (
                "h2","fused",size,hashes[enc]):
            raise ValueError("Incompatible H2 encoder and head")
        net = Unified(171).eval()
        net.load_state_dict(ck[enc]["state"],strict=True)
        model = Hydrogen().eval()
        model.load_state_dict(ck[head]["state"],strict=True)
        a,b = model.sites(torch.cat((x,net.features(x,n,e,g)),dim=1))
        p = torch.tensor([2.,100.,*pressures],dtype=torch.float64)
        z = b[0].double()[:,None]*p
        q = (a[0].double()[:,None]*(z/(1+z))).sum(0)
        if not torch.isfinite(q).all() or not (0 < q[0] <= q[1]):
            raise ValueError("Invalid H2 loadings")
        out["h2"] = dict(temperature_K=77., n_train=size, checkpoint_sha256_by_path=hashes,
            pressure_bar=pressures, uptake_g_L=q[2:].tolist(), a_g_L=a[0].tolist(),
            b_per_bar=b[0].tolist(), q_100_g_L=float(q[1]), q_2_g_L=float(q[0]),
            usable_g_L=float(q[1]-q[0]), retained_fraction=float(q[0]/q[1]))
    if task in ("xekr","all"):
        names = [f"mix/{seed}/best.pt" for seed in seeds]
        ck, hashes = checkpoints(weights,names)
        vals = []
        for seed,name in zip(seeds,names,strict=True):
            c = ck[name]
            if (c["task"],c["mode"],c["seed"]) != ("mix","full",seed):
                raise ValueError("Wrong mixture checkpoint")
            net = PoreCavNet("mix","full",171).eval()
            net.load_state_dict(c["state"],strict=True)
            _,(a,b) = net(x,n,e,x.new_zeros((1,2)),details=True)
            p = torch.tensor(pressures,dtype=torch.float64)
            vals.append(binary(a.double(),b.double(),p,net.feed.double())[0])
        q = torch.stack(vals).mean(0)
        if not torch.isfinite(q).all() or (q<0).any():
            raise ValueError("Invalid Xe/Kr predictions")
        out["xekr"] = dict(temperature_K=273.,seeds=list(seeds),checkpoint_sha256_by_path=hashes,
            mole_fraction={"Xe":.2,"Kr":.8},pressure_bar=pressures,
            uptake_mol_kg=dict(zip(("Xe","Kr"),q.tolist())))
    return out


def predict_tasks(cif, weights, pressures, task="co2n2", temperature=None, geometry=None,
                  size=97862, fold="auto", seed_mode="auto"):
    if temperature is None:
        temperature = {"h2":77., "xekr":273.}.get(task,298.)
    if task == "co2n2":
        return predict(cif, weights, pressures, temperature, geometry, size)
    nominal = {"h2":77., "xekr":273.}.get(task,298.)
    if temperature != nominal:
        raise ValueError(f"Expected {nominal:g} K for {task}. Each branch uses its fixed temperature.")
    if not pressures or not all(math.isfinite(p) and p >= 0 for p in pressures):
        raise ValueError("Supply finite nonnegative pressures in bar")
    if task in ("ch4n2","c3") and (geometry is not None or size != 97862):
        raise ValueError("CoRE transfer uses the 97862 encoder with zero geometry placeholders")
    if task == "xekr" and size != 97862:
        raise ValueError("Xe/Kr uses the 97862 benchmark")
    from core_inference import transfer
    raw = cif.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    atoms = parse_structure(raw)
    v11 = modern(weights)
    if not v11 and (task in ("h2","xekr") or seed_mode=="ensemble"):
        raise ValueError("This task requires the v1.1 weight bundle")
    seeds = (1,7,19) if v11 and seed_mode != "1" else (1,)
    out = {"cif_sha256":digest}
    if task in ("all","ch4n2","c3"):
        out = transfer(atoms,digest,weights,pressures,task,fold,seeds)
        out["ch4n2" if task=="ch4n2" else "c3"]["temperature_K"] = 298.
        if task=="all":
            out.pop("temperature_K")
            out["ch4n2"]["temperature_K"] = 298.
    if task in ("all","h2","xekr"):
        pure_data = predict(cif,weights,pressures,298.,geometry,size)
        if task=="all":
            out["co2n2"] = pure_data
        if v11:
            out["geometry_source"] = pure_data["geometry_source"]
            geo = [pure_data["geometry"][k] for k in FIELDS]
            out.update(storage_and_mix(atoms,weights,size,geo,pressures,task,seeds))
    return out


def transfer_csv(result, writer):
    writer.writerow(["task","quantity","gas","temperature_K","pressure_bar","value","unit","folds"])
    if "h2" in result:
        z = result["h2"]
        for p,v in zip(z["pressure_bar"],z["uptake_g_L"],strict=True):
            writer.writerow(["h2","uptake","H2",77,p,v,"g/L",""])
        for key in ("q_100_g_L","q_2_g_L","usable_g_L","retained_fraction"):
            writer.writerow(["h2",key,"H2",77,"",z[key],"1" if key=="retained_fraction" else "g/L",""])
    if "xekr" in result:
        z = result["xekr"]
        for gas,q in z["uptake_mol_kg"].items():
            for p,v in zip(z["pressure_bar"],q,strict=True):
                writer.writerow(["xekr","uptake_20_80",gas,273,p,v,"mol/kg",""])
    if "co2n2" in result:
        pure_data = result["co2n2"]
        for gas, fields in pure_data["gases"].items():
            for field, unit in [("uptake_mol_kg","mol/kg"), ("Qst_kJ_mol","kJ/mol")]:
                for p, v in zip(pure_data["pressure_bar"], fields[field], strict=True):
                    writer.writerow(["co2n2",field,gas,298,p,v,unit,""])
    if "ch4n2" in result:
        z = result["ch4n2"]
        for gas, q in z["uptake_mol_kg"].items():
            for p, v in zip(z["pressure_bar"], q, strict=True):
                writer.writerow(["ch4n2","uptake_50_50",gas,298,p,v,"mol/kg",z["folds"]])
    if "c3" in result:
        z = result["c3"]
        for gas, k in z["henry_mol_kg_Pa"].items():
            writer.writerow(["c3","Henry",gas,298,0,k,"mol/kg/Pa",z["folds"]])
        writer.writerow(["c3","S_inf","C3H8/C3H6",298,0,z["S_inf_C3H8_over_C3H6"],"1",z["folds"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cif", type=Path)
    parser.add_argument("--weights", type=Path, required=True, help="Pure best.pt or release tar.gz")
    parser.add_argument("--task", choices=("all","co2n2","ch4n2","c3","xekr","h2"), default="co2n2")
    parser.add_argument("--seeds", choices=("auto","1","ensemble"),default="auto")
    parser.add_argument("--fold", choices=["auto","0","1","2","3","4"], default="auto")
    parser.add_argument("--size", choices=(4996,97862), type=int, default=97862, help="Archive selection")
    parser.add_argument("--geometry", type=Path, help="Optional CIF-hash-bound MOFdb descriptor file")
    parser.add_argument("--pressure", type=float, nargs="+", default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--format", choices=("json","csv"), default="json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.temperature is None:
        args.temperature = {"h2":77., "xekr":273.}.get(args.task,298.)
    if args.task in ("h2","co2n2") and args.seeds != "auto":
        parser.error("Seed selection applies to CoRE and Xe/Kr only")
    if args.task in ("co2n2","h2","xekr") and args.fold != "auto":
        parser.error("--fold requires a CoRE task")
    if args.pressure is None:
        args.pressure = [0.,.01,.05,.09,.1,.5,.9,1.,2.5]
        if args.task != "co2n2":
            args.pressure.append(10.)
        if args.task=="all":
            args.pressure = sorted(args.pressure + [2.,5.,100.])
        if args.task=="h2":
            args.pressure = [0.,2.,100.]
        if args.task=="xekr":
            args.pressure = [1.,5.,10.]
    result = predict_tasks(args.cif, args.weights, args.pressure, args.task, args.temperature,
                           args.geometry, args.size, args.fold, args.seeds)
    if args.format == "json":
        text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    elif args.task != "co2n2":
        buf = io.StringIO()
        transfer_csv(result, csv.writer(buf, lineterminator="\n"))
        text = buf.getvalue()
    else:
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(["gas","temperature_K","pressure_bar","uptake_mol_kg","Qst_kJ_mol","geometry_source"])
        for gas, values in result["gases"].items():
            for p, q, h in zip(args.pressure, values["uptake_mol_kg"], values["Qst_kJ_mol"], strict=True):
                writer.writerow([gas, args.temperature, p, q, h, result["geometry_source"]])
        text = buf.getvalue()
    if args.output:
        args.output.write_text(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
