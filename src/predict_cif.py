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


def predict_tasks(cif, weights, pressures, task="co2n2", temperature=298., geometry=None,
                  size=97862, fold="auto"):
    if task == "co2n2":
        return predict(cif, weights, pressures, temperature, geometry, size)
    if temperature != 298.:
        raise ValueError("CoRE transfer tasks are calibrated only at 298 K")
    if not pressures or not all(math.isfinite(p) and p >= 0 for p in pressures):
        raise ValueError("Supply finite nonnegative pressures in bar")
    if task != "all" and (geometry is not None or size != 97862):
        raise ValueError("CoRE transfer uses the 97862 encoder with zero geometry placeholders")
    from core_inference import transfer
    raw = cif.read_bytes()
    out = transfer(parse_structure(raw), hashlib.sha256(raw).hexdigest(),
                   weights, pressures, task, fold)
    if task == "all":
        out["co2n2"] = predict(cif, weights, pressures, temperature, geometry, size)
    return out


def transfer_csv(result, writer):
    writer.writerow(["task","quantity","gas","temperature_K","pressure_bar","value","unit","folds"])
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
    parser.add_argument("--task", choices=("all","co2n2","ch4n2","c3"), default="co2n2")
    parser.add_argument("--fold", choices=["auto","0","1","2","3","4"], default="auto")
    parser.add_argument("--size", choices=(4996,97862), type=int, default=97862, help="Archive selection")
    parser.add_argument("--geometry", type=Path, help="Optional CIF-hash-bound MOFdb descriptor file")
    parser.add_argument("--pressure", type=float, nargs="+", default=None)
    parser.add_argument("--temperature", type=float, default=298.)
    parser.add_argument("--format", choices=("json","csv"), default="json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.task == "co2n2" and args.fold != "auto":
        parser.error("--fold requires a CoRE task")
    if args.pressure is None:
        args.pressure = [0.,.01,.05,.09,.1,.5,.9,1.,2.5]
        if args.task != "co2n2":
            args.pressure.append(10.)
    result = predict_tasks(args.cif, args.weights, args.pressure, args.task, args.temperature,
                           args.geometry, args.size, args.fold)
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
