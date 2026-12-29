"""One-shot label extraction only after every prediction has been sealed."""

import csv
import io
import os
import tarfile
import zipfile
from pathlib import Path

from blind_freeze import (
    LOCK,
    PRE,
    D,
    H,
    X,
    create,
    digest,
    jsonfile,
    now,
    sums,
    verify,
)
from harness import read


def check_seal():
    verify(LOCK)
    p = jsonfile(H / "protocol.json")
    assert digest(PRE) == p["frozen"]
    for path, h in p["source"].items():
        assert digest(Path(path)) == h
    for line in (H / "predictions.sha256").read_text().splitlines():
        h, path = line.split("  ", 1)
        assert digest(Path(path)) == h
    assert len(list((H / "predictions").glob("*/*/pred.csv"))) == 19
    for path, h in jsonfile(H / "inference.json")["models"].items():
        assert verify(Path(path)) == h
    assert all(
        int(r[k]) == 0
        for r in read(H / "overlap.csv")
        for k in ("overlap_id", "overlap_family", "overlap_sha")
    )
    assert digest(D / "benchmark.tar.gz") == jsonfile(X / "sources.json")["archive"]


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert not (H / "opened.json").exists()
    check_seal()
    ids = {r["id"]: r for r in read(H / "ids.csv")}
    schema = jsonfile(X / "schema.json")
    expected = jsonfile(H / "support.json")["coverage"]
    scripts = sorted(Path("src").absolute().glob("blind*.py"))
    sums(
        H / "preopen_source.sha256",
        [*scripts, Path("scripts/blind.sh").absolute(), X / "folds.csv", X / "aliases.csv", X / "dedup.json"],
    )
    create(
        H / "opened.json",
        {
            "timestamp": now(),
            "prediction_sha256": digest(H / "predictions.sha256"),
            "freeze_sha256": digest(PRE),
            "sources_sha256": digest(H / "preopen_source.sha256"),
            "authorization": "cards2-tell:cb2f14f5-2fd0-4a0b-a17a-d92b99bdfdc6",
        },
    )
    print("OPEN", now())
    data = {k: [] for k in schema}
    with tarfile.open(D / "benchmark.tar.gz", "r:gz") as tf:
        for member in tf:
            p = Path(member.name)
            if (
                not member.isfile()
                or len(p.parts) < 3
                or not p.name.startswith("benchmark.")
                or p.suffix != ".csv"
            ):
                continue
            k = p.parts[1]
            if expected[k]["ids"] == 0:
                continue
            fp = tf.extractfile(member)
            assert next(csv.reader([fp.readline().decode("utf-8-sig")])) == schema[k]
            for line in fp:
                c = line.partition(b",")[0].decode().strip('"')
                if c not in ids:
                    continue
                row = next(csv.reader([line.decode()]))
                assert row[0] == c and len(row) == len(schema[k])
                data[k].append([p.name, row])
    create(H / "benchmark_blind.json", data)
    for k, v in data.items():
        assert len(v) == expected[k]["rows"] and len({r[0] for _, r in v}) == expected[k]["ids"], k
    with (
        zipfile.ZipFile(io.BytesIO((D / "mofdb.zip").read_bytes())) as z,
        zipfile.ZipFile(H / "hmof_blind.zip", "x") as out,
    ):
        for c in sorted(ids):
            if c.startswith("hMOF-"):
                out.writestr(c + ".json", z.read(c + ".json"))
    sums(
        H / "opened.sha256",
        [
            H / k
            for k in (
                "opened.json",
                "benchmark_blind.json",
                "hmof_blind.zip",
                "predictions.sha256",
                "preopen_source.sha256",
            )
        ],
    )
    print("extracted", sum(map(len, data.values())), digest(H / "opened.sha256"))


if __name__ == "__main__":
    main()
