"""Exercise the acquisition and inference path on two BP01 training records without network I/O."""

import io, json, tempfile
from pathlib import Path
import numpy as np
import pyarrow as pa, pyarrow.parquet as pq
from field import Space, loadcal, restore, read, ROOT, STEP
import raw, run
from mirror import read as audio
from unittest.mock import patch
from itertools import islice
from source import sha


def main():
    rows = list(islice(audio("train"), 2))
    names = {j: p for j, p, *_ in read(ROOT / "anchors.json")["cases"]["train"]}
    labels = {j: (a, b) for j, p, a, b in read(ROOT / "anchors.json")["cases"]["train"]}
    encoded = []
    for _, x in rows:
        stream = io.BytesIO()
        np.save(stream, x, allow_pickle=False)
        encoded.append(stream.getvalue())
    tmp = ROOT.parent / "cache" / "layout"
    with tempfile.TemporaryDirectory(dir=tmp) as d:
        wd = Path(d)
        f = wd / "dev.parquet"
        pq.write_table(
            pa.table(dict(audio_path=[names[j] for j, x in rows], audio=encoded)),
            f,
            compression="zstd",
        )
        spec = dict(
            shards=[
                dict(
                    name="overlap_padded/" + f.name,
                    size=f.stat().st_size,
                    sha256=sha(f),
                    n=2,
                )
            ],
            cases={
                "train": [[i, names[j], *labels[j]] for i, (j, _) in enumerate(rows)]
            },
        )
        guard = run.Limits("cpu", 180, False)
        with patch.object(raw, "DIR", wd), patch.object(raw, "read", return_value=spec):
            checks = raw.extract(["train"], False, guard.mark)
            valid = raw.alignment("train", checks)
            for i, (_, a) in enumerate(raw.windows("train", checks)):
                assert np.array_equal(a, rows[i][1])
            net = restore(ROOT.parent / "cache" / "probe-field.npz", "cpu")
            pred = run.forecasts(
                Space(loadcal(), "cpu"), net, raw.windows("train", checks), guard
            )
            z = run.cut(pred, valid)
            assert all(
                k in z
                for k in ["learn_field", "boost_posterior", "delayed_peak", "reverse"]
            )
            print("artifact", run.commit(wd / "sample.npz", z), len(z))
            print("stored", z["origin"], z["lengths"])
    print("OK", len(run.hashcode()))


if __name__ == "__main__":
    main()
