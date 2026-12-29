"""Real CPU inference using the released example and a seed-1 checkpoint."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"
CIF = EX / "hMOF-3001056.cif"
WEIGHTS = Path(os.environ.get("THERMOPORE_WEIGHTS", EX / "unified_97862.pt")).resolve()


def test_cli_cif_only(tmp_path):
    # No metadata, training directories, reference values or GPU in this subprocess.
    local = tmp_path / "unit.cif"
    local.write_bytes(CIF.read_bytes())
    p = subprocess.run([sys.executable, "-B", str(ROOT/"src/predict_cif.py"), str(local),
                        "--weights", str(WEIGHTS), "--format", "csv",
                        "--pressure", "0", ".01", ".1", "1", "2.5"],
                       cwd=tmp_path, capture_output=True, text=True, timeout=300,
                       env={k:v for k,v in os.environ.items() if k not in ("O","A","D","R","Q","B","ARCH")})
    assert p.returncode == 0, p.stderr
    rows = list(csv.DictReader(io.StringIO(p.stdout)))
    assert len(rows) == 10
    for gas in ("CO2","N2"):
        items = [v for v in rows if v["gas"] == gas]
        q = np.array([float(v["uptake_mol_kg"]) for v in items])
        h = np.array([float(v["Qst_kJ_mol"]) for v in items])
        assert q.shape == (5,) and q[0] == 0 and (np.diff(q) > 0).all()
        assert np.isfinite(q+h).all() and (h > 0).all()


def test_example_against_exported_predictions():
    from predict_cif import predict
    refs = json.loads((EX/"reference_predictions.json").read_text())
    assert len(refs) == 14
    pressures = sorted({float(field.split("_")[-1]) for field in refs})
    for budget in ([4996,97862] if WEIGHTS.name.endswith(".tar.gz") else [97862]):
        result = predict(CIF, WEIGHTS, pressures, geometry=CIF.with_suffix(".geometry.json"), size=budget)
        assert result["n_train"] == budget
        if budget == 97862:
            assert result["checkpoint_sha256"] == hashlib.sha256((EX/"unified_97862.pt").read_bytes()).hexdigest()
        for field, values in refs.items():
            gas, kind, pressure = field.split("_")
            item = result["gases"][gas]
            assert all(len(item[k]) == 6 for k in ("a_mol_kg","b_ref_per_bar","h_kJ_mol"))
            value = item["uptake_mol_kg" if kind=="q" else "Qst_kJ_mol"][pressures.index(float(pressure))]
            np.testing.assert_allclose(value, values[f"unified_{budget}"], rtol=.001, atol=1e-6)


def test_bad_geometry_and_pressure(tmp_path):
    from predict_cif import predict
    with pytest.raises(ValueError, match="pressure"):
        predict(CIF, WEIGHTS, [-1])
    f = tmp_path/"mismatch.json"
    f.write_text("{}")
    with pytest.raises(ValueError, match="SHA-256"):
        predict(CIF, WEIGHTS, [1], geometry=f)
