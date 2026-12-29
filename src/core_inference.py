"""CPU transfer from the frozen 97,862-crystal encoder. No adsorbate labels."""
import csv
import hashlib
import io
import json
import lzma
from pathlib import Path
import tarfile

import numpy as np
import torch

from arch_net import binary, PoreCavNet, C3, CH
from arch_unified import Unified
from cif_features import inputs, olefin_probes

ROOT = Path(__file__).resolve().parents[1]


def checkpoints(path, names):
    """Read only expected files, without extracting a release into the filesystem."""
    path = Path(path)
    if path.is_dir():
        data = {name: (path / name).read_bytes() for name in [*names, "SHA256SUMS"]}
    elif path.name.endswith(".tar.gz"):
        with tarfile.open(path, "r:gz") as f:
            data = {}
            for name in [*names, "SHA256SUMS"]:
                item = f.getmember("weights/" + name)
                if not item.isfile() or item.size > 16_000_000:
                    raise ValueError("Invalid weight file " + name)
                data[name] = f.extractfile(item).read()
    else:
        raise ValueError("Transfer tasks require the release tar.gz or extracted weights directory")
    sums = {name: sha for sha, name in
            (line.split("  ", 1) for line in data.pop("SHA256SUMS").decode().splitlines())}
    for name, raw in data.items():
        if hashlib.sha256(raw).hexdigest() != sums[name]:
            raise ValueError("Checkpoint digest mismatch for " + name)
    return {k: torch.load(io.BytesIO(v), map_location="cpu", weights_only=True)
            for k, v in data.items()}, {k: sums[k] for k in data}


def known_folds(digest):
    """Identify exact development CIF bytes only. A new serialization is unseen here."""
    root = ROOT / "splits"
    folds = json.loads((root / "folds.json").read_bytes())
    with lzma.open(root / "splits.csv.xz", "rt", newline="") as f:
        ids = {r["id"] for r in csv.DictReader(f)
               if r["role"] != "blind" and digest in r["sha256"].split("|")}
    selected = {}
    for task in (CH, C3):
        matches = [i for i, batch in enumerate(folds[task]) if ids.intersection(batch)]
        if len(matches) > 1:
            raise ValueError("Conflicting fold metadata")
        if matches:
            selected[task] = matches[0]
    return selected


@torch.inference_mode()
def transfer(atoms, digest, path, pressures, task, fold="auto", seeds=(1,)):
    tasks = {"all": [CH, C3], "ch4n2": [CH], "c3": [C3]}[task]
    known = known_folds(digest)
    chosen = {}
    for key in tasks:
        if key in known:
            if fold != "auto" and str(fold) != str(known[key]):
                raise ValueError("Known development CIF requires its held-out fold")
            chosen[key] = [known[key]]
        else:
            chosen[key] = list(range(5)) if fold == "auto" else [int(fold)]
    encoder = "unified_97862/best.pt"
    def filename(k, fold_id, seed):
        prefix = "core" if seed == 1 else f"core_extra/{seed}"
        return f"{prefix}/{k}/{fold_id}/best.pt"
    names = [encoder] + [filename(k,f,seed) for k in tasks for f in chosen[k] for seed in seeds]
    weights, hashes = checkpoints(path, names)
    ck = weights[encoder]
    if (ck["size"], ck["seed"]) != (97862, 1):
        raise ValueError("Incorrect transfer encoder")
    net = Unified(171).eval()
    net.load_state_dict(ck["state"], strict=True)
    # CoRE arrays had five zero placeholders and 2^15 radial insertions.
    x, n, e, graph = inputs(atoms, [0.]*5, power=15)
    latent = net.features(x, n, e, graph)
    p = torch.tensor(pressures, dtype=torch.float64)
    out = {"temperature_K": 298., "cif_sha256": digest, "checkpoint_sha256_by_path": hashes}
    for key in tasks:
        prior = torch.zeros((1, 2))
        parts = [x]
        if key == C3:
            lj = olefin_probes(atoms)
            # Channels 30 and 31 are the native propane/propylene log moments.
            prior = lj[:, 30:32] + torch.log(6.02214076e-4 / (8.314462618 * 298 * x[:, 6:7]))
            parts.append(lj)
        xx = torch.cat(parts + [latent], dim=1)
        preds = []
        for f in chosen[key]:
            members = []
            for seed in seeds:
                ck = weights[filename(key,f,seed)]
                if (ck["task"], ck["mode"], ck["seed"]) != (key, "full", seed):
                    raise ValueError("Wrong transfer checkpoint")
                model = PoreCavNet(key, "full", xx.shape[1]).eval()
                model.load_state_dict(ck["state"], strict=True)
                _, (a, b) = model(xx, n, e, prior, details=True)
                if key == CH:
                    value = binary(a.double(), b.double(), p, model.feed.double())[0]
                else:
                    value = (a.double()[:, None] * b.double()).sum(-1)[0] * 1.e-5
                if not torch.isfinite(value).all() or (value < 0).any():
                    raise ValueError("Non-finite or negative prediction")
                members.append(value)
            stack = torch.stack(members)
            value = stack.mean(0) if key == CH else stack.log().mean(0).exp()
            preds.append(value)
        values = torch.stack(preds)
        avg = values.mean(dim=0)
        meta = dict(seeds=list(seeds), folds=chosen[key], selection="exact_bytes_oof" if key in known else
                    ("fold_average" if fold == "auto" else "explicit_fold"))
        if key == CH:
            out["ch4n2"] = dict(**meta, mole_fraction={"CH4": .5, "N2": .5},
                pressure_bar=pressures, uptake_mol_kg=dict(zip(("CH4","N2"),avg.tolist())),
                fold_sd_mol_kg=dict(zip(("CH4","N2"),values.std(0, unbiased=False).tolist())))
        else:
            # The two raw outputs after selectivity are K8, K6 in this order.
            out["c3"] = dict(**meta, henry_mol_kg_Pa=dict(zip(("C3H8","C3H6"), avg.tolist())),
                S_inf_C3H8_over_C3H6=float(avg[0]/avg[1]),
                fold_selectivity=(values[:,0]/values[:,1]).tolist())
    return out
