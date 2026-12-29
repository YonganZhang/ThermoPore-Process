"""CPU regression against archived seed-1 out-of-fold predictions."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from predict_cif import predict_tasks

ROOT = Path(__file__).resolve().parents[1]
CIF = ROOT / "examples/YIWNIB_clean.cif"
ARCHIVE = Path(os.environ.get("THERMOPORE_WEIGHTS", ROOT / "ThermoPore-Process-v1.0-weights.tar.gz"))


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
    ref = json.loads(CIF.with_suffix(".reference.json").read_text())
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
