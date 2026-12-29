"""Purely structural inputs to the 171-variable hMOF model."""
import io
import json
import sys
import tempfile
import subprocess
from pathlib import Path

import numpy as np
from ase.io import write
from ase.io.cif import parse_cif

FIELDS = ("pld", "lcd", "void_fraction", "surface_area_m2g", "surface_area_m2cm3")


def parse_structure(raw):
    blocks = [b for b in parse_cif(io.BytesIO(raw)) if b.has_structure()]
    if len(blocks) != 1:
        raise ValueError("Expected a single CIF structure")
    b = blocks[0]
    if not all(float(x) == 1 for x in (b._get_fractional_occupancies() or [])):
        raise ValueError("Partial occupancy requires a resolved ordered structure")
    if b._get_spacegroup_number() == 1 and len(b._get_sitesym() or []) <= 1:
        a = b.get_unsymmetrized_structure()
        a.pbc = True
    else:
        a = b.get_atoms()
    if not a.pbc.all() or not len(a) or a.cell.rank != 3 or not np.isfinite(a.positions).all():
        raise ValueError("Expected a periodic crystal with a nondegenerate unit cell")
    a.wrap()
    return a


def geometry_from_structure(atoms):
    try:
        return _measure(atoms)
    except ValueError as error:
        if not str(error).startswith("Zeo++ failed."):
            raise
        # Voronoi degeneracy in high-symmetry cells. Never change graph or insertion inputs.
        checks = []
        for seed, amplitude in [(1, 1.e-5), (2, 2.e-5)]:
            copy = atoms.copy()
            copy.positions += np.random.default_rng(seed).uniform(-amplitude, amplitude, copy.positions.shape)
            copy.wrap()
            checks.append(_measure(copy))
        if max(abs(checks[0][k]-checks[1][k]) for k in ("pld","lcd")) > .01:
            raise ValueError("Unstable tessellation. Supply verified geometric descriptors.") from error
        return dict(checks[0], geometry_jitter_A=1.e-5, validation_jitter_A=2.e-5)


def _measure(atoms):
    # Isolate native Zeo++ stdout and auxiliary files from machine-readable output.
    with tempfile.TemporaryDirectory() as tmp:
        write(Path(tmp)/"unit.cif", atoms, format="cif")
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve().with_name("zeo_geometry.py")),
                               "unit.cif"], cwd=tmp, capture_output=True, timeout=180)
        result = Path(tmp)/"geometry.json"
        if proc.returncode or not result.exists():
            raise ValueError("Zeo++ failed. Provide a verified geometry sidecar. " +
                             (proc.stdout + proc.stderr)[-500:].decode(errors="replace"))
        g = json.loads(result.read_text())
    rho = atoms.get_masses().sum() / atoms.get_volume() * 1.66053906660
    if not np.isclose(g['zeo_density'], rho, rtol=.01):
        raise ValueError("Zeo++ and ASE disagree on unit-cell mass density")
    return g
