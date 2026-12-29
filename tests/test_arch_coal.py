"""Exercise the 4B CSV contract and the actual downstream loader with a temporary input."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from arch_coal import COLUMNS, KINDS, ROOT, inputs
from arch_coal_export import FLOOR, context, export, loader, scores, violations
from q3metrics import targets


def check():
    meta, split, _, y, spec = inputs()
    assert json.loads((ROOT / "split.json").read_bytes()) == spec
    all_ids = [c for part in split for c in part]
    truth = targets("independent", all_ids)
    np.testing.assert_array_equal(y, np.stack([truth[c] for c in all_ids])[:, COLUMNS])
    ids = split[2]
    family = np.array([meta[c]["group"] for c in ids])
    v = context(ids)
    bad = v.copy()
    bad[1, 1] = -1
    bad[1, 5] = 0
    bad[2, 6] = bad[2, 5] * 0.25
    bad[4, 10] = -1
    assert len(ids) == 200 and (v > 0).all()
    with TemporaryDirectory(dir=ROOT) as d:
        folder = Path(d)
        adapted = {}
        for key in KINDS:
            z = v if key == "phys_4996" else bad
            adapted[key], changes = export(folder, key, ids, z)
            assert len(changes) == (0 if key == "phys_4996" else 2)
            np.testing.assert_array_equal(adapted[key][:, 7:], z[:, 7:])
        assert adapted["spb_multi"][1, 1] == FLOOR and bad[1, 1] == -1
        print("loader", loader(folder, ids, adapted))
    row, details = violations("spb_multi", ids, bad)
    assert row[2]["negative_points"] == 1 and row[2]["any_bad_ids"] == 2 and len(details) == 3
    point, per, paired = scores(y[-200:].astype(float), {"spb_multi": bad, "phys_4996": v}, family)
    assert len(point) == 8 and len(per) == 28 and len(paired) == 16
    assert {r["n_ids"] for r in point} == {159, 200}
    print("4B tests passed", min(r["valid_draws"] for r in paired), "valid draws")


if __name__ == "__main__":
    check()
