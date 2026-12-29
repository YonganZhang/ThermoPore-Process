"""Offline, CPU-only fixture tree. Never resolve a developer's training cache."""
import os
import lzma
import shutil
import tempfile
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
_sandbox = tempfile.TemporaryDirectory(prefix="thermopore-")
base = Path(_sandbox.name)
shutil.copytree(ROOT/"tests/fixtures", base, dirs_exist_ok=True)
shutil.copytree(ROOT/"splits", base, dirs_exist_ok=True)
for packed in base.rglob("*.xz"):
    packed.with_suffix("").write_bytes(lzma.decompress(packed.read_bytes()))
os.environ.update({k: str(base) for k in ("Q","A","O","D","R","B","ARCH","TMPDIR")})
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
# Distinct synthetic coefficients for the rotation test only, not a production UFF.
ff = base / "src/spbnet/data/libs/GRIDAYS/FF/UFF_FF.def"
ff.parent.mkdir(parents=True)
ff.write_text("# fixture\n1 C 0 0 50 3.4\n2 O 0 0 60 3.1\n3 Zn 0 0 70 3.6\n")

@pytest.fixture(scope="session")
def graphs_cpu():
    import numpy as np
    from ase import Atoms
    from geometry import features
    rng = np.random.default_rng(105)
    return [features(Atoms('Zn2C6O4', scaled_positions=rng.uniform(.05,.95,(12,3)),
                           cell=[8+i,9,10], pbc=True)) for i in range(3)]
