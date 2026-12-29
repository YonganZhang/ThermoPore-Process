"""Independent, read-only closeout of the first Q2.2 pilot. No torch or model calls."""
import csv
import json
import math
import os
from pathlib import Path
from statistics import fmean, median

OUT = Path(os.environ["O"])
if not __debug__:
    raise RuntimeError("Run with assertions enabled")


def rows(file):
    with file.open() as stream:
        return list(csv.DictReader(stream))


def data(file):
    return json.loads(file.read_bytes())


def agree(actual, expected):
    assert math.isclose(actual, float(expected), rel_tol=1e-10, abs_tol=1e-12), (actual, expected)


def keyed(file, field):
    values = {}
    for row in rows(file):
        key = row["task"], int(row["seed"]), row["sample_id"]
        value = float(row[field])
        assert math.isfinite(value) and key not in values
        values[key] = value
    return values


def audit():
    panel = data(OUT / "pilot.json")
    cfg = data(Path("configs/pilot.json"))
    gate = data(OUT / "gate.json")
    table = rows(OUT / "metrics.csv")
    cols = data(Path("configs/tasks.json"))
    co2 = cols["CO2"]["columns"][:5]
    c3 = cols["c3h6c3h8coremof"]["columns"][:1]
    h = data(OUT / "clean_hmof.json")
    b = {r["id"]: float(r["6"]) for r in rows(OUT / "c3h6c3h8coremof.csv")}
    cases = {("A", s, 0, k) for s in cfg["seeds"] for k in cfg["models"]}
    cases |= {("B", 7, f, k) for f in cfg["folds"] for k in cfg["models"]}
    results = {}
    samples = 0
    checks = 0
    speeds = []
    profiles = []
    for task in "AB":
        rec = data(OUT / f"profile{task}" / "training.json")
        assert rec["violations"] == 0 and rec["steps"] > 0
        profiles.append(rec["speed"])
        checks += rec["checks"]
    for record, summary in zip(table, gate["rows"], strict=True):
        task, k = record["task"], record["model"]
        s, f = int(record["seed"]), int(record["fold"])
        key = task, s, f, k
        cases.remove(key)
        assert key == (summary["task"], summary["seed"], summary["fold"], summary["model"])
        folder = OUT / "runs" / task / f"{s}-{f}" / k
        truth = keyed(folder / "truth.csv", "truth")
        pred = keyed(folder / "pred.csv", "prediction")
        ids = panel[task][2 if task == "A" else f]
        names = co2 if task == "A" else c3
        assert len(ids) == int(record["n"]) == summary["n"]
        assert truth.keys() == pred.keys() == {(name, s, i) for name in names for i in ids}
        samples += len(pred)
        saved = data(folder / "metrics.json")
        scores = {score["task"]: score for score in saved["scores"]}
        assert set(scores) == set(names)
        maes = []
        for name in names:
            y = [truth[name, s, i] for i in ids]
            for i, observed in zip(ids, y):
                original = h[i][name] if task == "A" else b[i]
                assert math.isclose(observed, original, rel_tol=1e-6, abs_tol=1e-8)
            errors = [abs(pred[name, s, i] - truth[name, s, i]) for i in ids]
            squares = sorted((e * e for e in errors), reverse=True)
            total, top = math.fsum(squares), math.fsum(squares[:5])
            mean = fmean(y)
            r2 = 1 - total / math.fsum((v - mean) ** 2 for v in y)
            maes.append(fmean(errors))
            agree(maes[-1], scores[name]["value"])
            agree(r2, scores[name]["r2"])
            agree(top / total, scores[name]["worst5_sse_share"])
        values = dict(primary=fmean(maes[:3]), full=fmean(maes))
        if task == "B":
            values.update(r2=r2, tail=top / total)
        for field, value in values.items():
            for report in (saved, record, summary):
                agree(value, report[field])
        if task == "B":
            values.update(top5_sse=top, total_sse=total)
        if k != "lightgbm":
            run = folder / "0" if k == "spb_single" else folder
            t = data(run / "training.json")
            assert (run / "best.pt").is_file() and t["steps"] > 0
            assert (t["task"], t["seed"], t["fold"], t["kind"]) == key
            assert len(t["curve"]) == cfg["epochs"] and t["peak_reserved"] <= t["limit"]
            assert math.isclose(t["val_replay"], min(v[1] for v in t["curve"]), rel_tol=.005, abs_tol=1e-5)
            agree(t["speed"], median(v[2] for v in t["curve"]))
            if k == "pore":
                assert 5_000_000 <= t["params"] <= 9_000_000
                speeds.append(t["speed"])
                values.update(speed=t["speed"], peak_reserved=t["peak_reserved"])
                for report in (t, data(run / "checks.json")):
                    assert report["violations"] == 0 and report["checks"] > 0
                    checks += report["checks"]
        results[key] = values
    missing = {str(OUT / "runs" / task / f"{s}-{f}" / k) for task, s, f, k in cases}
    assert missing == set(gate["missing"]) and len(results) + len(missing) == 40
    assert all(not (Path(p) / "metrics.json").exists() for p in missing)
    assert sorted(speeds + profiles) == sorted(gate["speed"]) and min(gate["speed"]) >= 15
    assert checks == gate["checks"] and gate["violations"] == 0
    losses = {}
    for f in cfg["folds"]:
        metrics = {k: results["B", 7, f, k] for k in cfg["models"] if ("B", 7, f, k) in results}
        if "pore" not in metrics:
            continue
        lost = [(k, m) for k in ("spb_single", "spb_multi") if k in metrics
                for m in ("primary", "tail") if metrics["pore"][m] >= metrics[k][m]]
        if lost:
            losses[f] = lost
    upper = len(cfg["folds"]) - len(losses)
    assert upper < 4 and gate["status"] == "STOP"
    assert data(OUT / "STOP.json")["failed_folds"] == len(losses)
    return dict(status="STOP", completed=len(results), missing=len(missing),
                predictions_verified=samples, physics_checks=checks, violations=0,
                failed_criteria=losses, max_possible_wins=upper, required_wins=4,
                results={"/".join(map(str, key)): row for key, row in results.items()})


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
