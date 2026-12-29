"""CPU regression against archived seed-1 out-of-fold predictions."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from predict_cif import predict_tasks, modern

ROOT = Path(__file__).resolve().parents[1]
CIF = ROOT / "examples/YIWNIB_clean.cif"
ARCHIVE = Path(os.environ.get("THERMOPORE_WEIGHTS", ROOT / "ThermoPore-Process-v1.1-weights.tar.gz"))


def test_transfer_guards():
    with pytest.raises(ValueError, match="298"):
        predict_tasks(CIF, ARCHIVE, [1], "ch4n2", temperature=315)
    with pytest.raises(ValueError, match="held-out"):
        predict_tasks(CIF, ARCHIVE, [1], "c3", fold="1")


def test_all_cpu(tmp_path):
    if not ARCHIVE.is_file() and "THERMOPORE_WEIGHTS" not in os.environ:
        pytest.skip("Set THERMOPORE_WEIGHTS to the release tar.gz for transfer regression")
    src = tmp_path / "renamed.cif"
    src.write_bytes(CIF.read_bytes())
    ref = json.loads(((ROOT / "examples/release_1_1_reference.json") if modern(ARCHIVE) else CIF.with_suffix(".reference.json")).read_text())
    result = subprocess.run([sys.executable, str(ROOT / "src/predict_cif.py"), str(src),
        "--weights", str(ARCHIVE.resolve()), "--task", "all", "--pressure", "0", ".1", "1", "10"],
        cwd=tmp_path, text=True, capture_output=True, timeout=600)
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    for key in ["ch4n2", "c3"]:
        assert data[key]["folds"] == [0] and data[key]["selection"] == "exact_bytes_oof"
    gas = data["ch4n2"]["uptake_mol_kg"]
    assert gas["CH4"][0] == gas["N2"][0] == 0
    np.testing.assert_allclose(gas["CH4"][1:] + gas["N2"][1:], ref["ch4n2"], rtol=1e-3)
    c3 = data["c3"]
    k = c3["henry_mol_kg_Pa"]
    s = c3["S_inf_C3H8_over_C3H6"]
    assert s == pytest.approx(k["C3H8"] / k["C3H6"])
    np.testing.assert_allclose([s, k["C3H8"], k["C3H6"]], ref["c3h6c3h8coremof"], rtol=1e-3)
    for g in ["CO2", "N2"]:
        q = data["co2n2"]["gases"][g]["uptake_mol_kg"]
        assert q[0] == 0 and np.all(np.diff(q) >= 0)
    if modern(ARCHIVE):
        assert data["c3"]["seeds"] == data["ch4n2"]["seeds"] == [1,7,19]
        assert data["h2"]["temperature_K"] == 77 and data["xekr"]["temperature_K"] == 273


def test_storage_and_binary_mixture():
    if not modern(ARCHIVE):
        pytest.skip("Requires v1.1 archive")
    example = ROOT / "examples/hMOF-3001056.cif"
    side = example.with_suffix(".geometry.json")
    ref = json.loads((ROOT / "examples/release_1_1_reference.json").read_text())
    for size in (4996,97862):
        h = predict_tasks(example, ARCHIVE, [0,2,100], "h2", 77., side, size)["h2"]
        q0, lo, hi = h["uptake_g_L"]
        assert q0 == 0 and hi >= lo > 0
        assert hi-lo == pytest.approx(h["usable_g_L"])
        assert lo/hi == pytest.approx(h["retained_fraction"])
        np.testing.assert_allclose([hi,lo],ref["h2"][str(size)],rtol=.001)
    xe = predict_tasks(example,ARCHIVE,[1,5,10],"xekr",273.,side)["xekr"]
    gas = xe["uptake_mol_kg"]
    np.testing.assert_allclose(gas["Xe"]+gas["Kr"],ref["mix"],rtol=.001)
    assert xe["seeds"]==[1,7,19]
    with pytest.raises(ValueError,match="77"):
        predict_tasks(example,ARCHIVE,[2,100],"h2",298.,side)
