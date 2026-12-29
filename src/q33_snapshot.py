"""Decode the sealed snapshot with the training parser's separate 35 bar channel."""

import os
import shutil
from pathlib import Path

import blind_evaluate as evaluation
from blind_freeze import H, create, digest, verify

project = evaluation.projected_labels


def separate_units(raw, cid):
    # src/audit.py:hmof excludes 35 bar before testing the mol/kg unit.
    # Retain this extra channel for inventory, never use it for scoring.
    choose = dict(raw, isotherms=[])
    extra = {}
    for curve in raw["isotherms"]:
        if curve["adsorptionUnits"] != "cm3(STP)/cm3":
            choose["isotherms"].append(curve)
            continue
        assert curve["temperature"] == 298 and curve["pressureUnits"] == "bar"
        (point,) = curve["isotherm_data"]
        (species,) = point["species_data"]
        assert float(point["pressure"]) == 35 and species["name"] == "Methane"
        assert not extra
        extra["CH4_q_35_cm3STP_per_cm3"] = evaluation.value(species.get("adsorption"))
    return project(choose, cid) | extra


if __name__ == "__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert not (H / "summary.json").exists() and not (H / "truth.csv").exists()
    parser = Path("src/audit.py").absolute()
    src = Path(__file__).resolve()
    shutil.copyfile("./tmp/q33_open.log", H / "opening.log")
    create(H / "adapter.json", {
        "parser_sha256": verify(parser), "adapter_sha256": digest(src),
        "snapshot_sha256": digest(H / "opened.sha256"),
        "reason": "Unit assertion on extra 35 bar volumetric methane, before any scoring. Keep a named inventory column. The original fitted pressure grids, physical units, predictions, metric code and support rules are unchanged. Read only the single extracted snapshot."
    })
    evaluation.projected_labels = separate_units
    evaluation.main()
