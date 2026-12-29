"""Offline acceptance for the numerical release, with no figure generation."""
import ast
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pytest
import verify_paper_tables as replay


def test_paper(capsys):
    replay.main()
    log = capsys.readouterr().out
    for group in "T1 S1a S2a S2b S3 Fig2 Fig3 Fig4 Fig5 Fig6 Repair Prices Beds H2".split():
        assert f"PASS {group} (" in log


def test_reject_changed_value(monkeypatch):
    original = replay.rows

    def modified(name):
        block = original(name)
        if name == "replay/static":
            block[0]["purity_pct"] = "0"
        return block

    monkeypatch.setattr(replay, "rows", modified)
    with pytest.raises(ValueError, match="T1 vacuum"):
        replay.winners()


def test_figure_inputs():
    paths = set()
    for script in (replay.ROOT / "figures/scripts").glob("plot_fig*.py"):
        code = script.read_text()
        ast.parse(code)
        assert "outputs/stage3_" not in code
        paths.update(re.findall(r"ROOT / '(data_summary/[^']+)'", code))
    assert len(paths) == 34
    for name in paths:
        p = replay.ROOT / name
        if p.suffix == ".npz":
            with np.load(p, allow_pickle=False) as z:
                assert z["pred"].shape == z["y"].shape
        elif p.suffix == ".json":
            assert json.loads(p.read_text())
        else:
            assert len(pd.read_csv(p)) > 0
