"""Build new grouped folds from the public non-MOF tables. No historical random folds reused."""

import csv
import functools
import io
import operator
import os
import zipfile
from collections import Counter, defaultdict

import numpy as np

from blind_freeze import LOCK, B, H, O, Q, X, create, digest, jsonfile, verify
from blind_inventory import CROSS
from harness import emit, read
from inventory import sha


def alias_groups(pairs):
    parent = {}

    def root(x):
        parent.setdefault(x, x)
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for ident, tag in pairs:
        a, b = root("id:" + ident), root("tag:" + tag)
        parent[max(a, b)] = min(a, b)
    return {k[3:]: root(k) for k in parent if k.startswith("id:")}


def assign(group):
    counts = Counter(group.values())
    load = [0] * 5
    by = {}
    for g in sorted(counts, key=lambda s: (-counts[s], sha(s.encode()))):
        f = load.index(min(load))
        load[f] += counts[g]
        by[g] = f
    assert min(load) > 0
    return {k: by[v] for k, v in group.items()}, load


def tag(name, c, seq):
    if name == "cof":
        assert "_relaxed" in c, c
        return c.split("_relaxed")[0].split("_")[-1]
    if name == "ppn":
        assert c.startswith("hPPN_") and c.split("_")[2].isdigit(), c
        return c.split("_")[2]
    return seq["zeolite/" + c]


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    verify(LOCK)
    seq = jsonfile(X / "coordination.json")
    schema = jsonfile(X / "schema.json")
    t, h = jsonfile(O / "benchmark_ids.json")
    info = jsonfile(X / "sources.json")
    assert digest(B / "cross.zip") == info["subset"]
    meta = {r["id"]: r for r in read(O / "splits.csv")}
    pop = jsonfile(Q / "cohort.json")
    base = set(pop["full"] + pop["core"] + [r["id"] for r in read(H / "ids.csv")])
    groups = {meta[c]["group"] for c in base}
    base_sha = {v for c in base for v in meta[c]["sha256"].split("|")}
    registry = []
    summ = {}
    alias_rows = []
    z = zipfile.ZipFile(io.BytesIO((B / "cross.zip").read_bytes()))
    for name in CROSS:
        names = schema[name][1:]
        hashes = {}
        members = defaultdict(set)
        values = defaultdict(list)
        idsplit = defaultdict(set)
        hashsplit = defaultdict(set)
        for path in sorted(z.namelist()):
            if not path.startswith(name + "/benchmark."):
                continue
            fold = path.split(".")[1]
            rr = csv.reader(io.StringIO(z.read(path).decode("utf-8-sig")))
            assert next(rr) == schema[name]
            for row in rr:
                if not row:
                    continue
                c = row[0]
                cid = c.removesuffix(".0") if name == "zeolite" else c
                hs = h[name][cid]
                assert c not in base and hs not in base_sha and meta[c]["group"] not in groups
                assert hs in meta[c]["sha256"].split("|")
                assert hashes.setdefault(cid, hs) == hs
                members[hs].add(cid)
                idsplit[cid].add(fold)
                hashsplit[hs].add(fold)
                values[cid].append([float(x or "nan") for x in row[1:]])
        assert set(hashes) == {
            c.removesuffix(".0") if name == "zeolite" else c
            for c in functools.reduce(operator.iadd, t[name].values(), [])
        }
        links = [(hs, tag(name, c, seq)) for c, hs in hashes.items()]
        group = alias_groups(links)
        ff, freq = assign(group)
        xids = []
        targets = []
        fam = []
        folds = []
        conflicts = 0
        for hs, cs in sorted(members.items()):
            ref = min(cs)
            key = name + "/" + ref
            assert sha(z.read(key + ".cif")) == hs
            fg = name + "_" + sha(group[hs].encode())[:24]
            row = np.vstack([np.asarray(values[c], float) for c in sorted(cs)])
            assert row.shape[1] == len(names)

            # Collapse repeated rows per ID first, then equal weight per distinct ID.
            def avg(v):
                good = np.isfinite(v)
                return np.divide(
                    np.nansum(v, 0), good.sum(0), out=np.full(v.shape[1], np.nan), where=good.sum(0) > 0
                )

            y = avg(np.vstack([avg(np.asarray(values[c])) for c in sorted(cs)]))
            wrong = [k for j, k in enumerate(names) if len(set(row[np.isfinite(row[:, j]), j])) > 1]
            conflicts += int(bool(wrong))
            xids.append(key)
            targets.append(y)
            fam.append(fg)
            folds.append(ff[hs])
            for c in sorted(cs):
                alias_rows.append(
                    {
                        "dataset": name,
                        "normalized_id": c,
                        "canonical": key,
                        "sha256": hs,
                        "group": fg,
                        "fold": ff[hs],
                        "source_folds": "|".join(sorted(idsplit[c])),
                        "source_rows": len(values[c]),
                        "conflict_columns": "|".join(wrong),
                        "proxy": tag(name, c, seq),
                    }
                )
            registry.append(
                {
                    "dataset": name,
                    "key": key,
                    "sha256": hs,
                    "group": fg,
                    "fold": ff[hs],
                    "source_ids": len(cs),
                    "source_rows": len(row),
                }
            )
        y = np.stack(targets)
        summ[name] = {
            "rows": sum(map(len, values.values())),
            "unique_ids": len(hashes),
            "unique_sha": len(xids),
            "id_crossfold": sum(len(v) > 1 for v in idsplit.values()),
            "sha_crossfold": sum(len(v) > 1 for v in hashsplit.values()),
            "duplicate_rows": sum(map(len, values.values())) - len(hashes),
            "sha_alias_ids": len(hashes) - len(xids),
            "conflicting_hashes": conflicts,
            "families": len(set(fam)),
            "folds": freq,
            "finite": dict(zip(names, np.isfinite(y).sum(0).tolist(), strict=True)),
            "excluded_overlap": 0,
        }
        print(name, summ[name])
        np.savez(X / (name + "_data.npz"), ids=xids, y=y, fold=folds, family=fam, keys=names)
    for key in ("normalized_id", "sha256", "group", "canonical"):
        bound = {}
        for r in alias_rows:
            assert bound.setdefault(r[key], r["fold"]) == r["fold"]
    assert len(registry) == len({r["sha256"] for r in registry}) == jsonfile(X / "packed.json")["n"]
    emit(X / "folds.csv", registry)
    emit(X / "aliases.csv", alias_rows)
    create(X / "dedup.json", summ)


if __name__ == "__main__":
    main()
