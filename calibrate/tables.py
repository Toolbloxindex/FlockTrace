"""Condense the recovered archive into caller-free inputs for repeatable scoring."""

import argparse, io
from pathlib import Path
import numpy as np
from unseen import (
    HERE,
    PROJECT,
    FLOCKS,
    arrays,
    sha,
    read,
    PLAN,
    PATHS,
    source,
    date,
    checked,
    flock,
    partition,
)
from indexed import waveforms

EVIDENCE = HERE / "inputs"
K = ("q", "s", "ref", "level", "rms")


def file(k):
    return EVIDENCE / f"bp0{k}.npz"


def select(k, whole):
    if whole:
        return np.array(
            [i for i, name in enumerate(checked(arrays(PATHS))) if flock(name) == k],
            dtype=np.int32,
        )
    plan = read(PLAN)[str(k)]
    return np.array(plan["calibrate"] + plan["test"], dtype=np.int32)


def build(folder):
    from recover import guard, shards, FILE
    from measure import positions
    from capture import SHORT
    import pyarrow.parquet as pq

    guard()
    names = checked(arrays(PATHS))
    expected = read(FILE)
    assert partition() == read(PLAN)
    pts = {}
    for rec in SHORT["files"]:
        p = PROJECT / "cache" / "ordinary" / rec["name"]
        assert sha(p.read_bytes()) == rec["sha256"]
        for r in pq.read_table(
            p, columns=["audio_path", "keypoints_3d"], use_threads=False
        ).to_pylist():
            x = np.load(io.BytesIO(r["keypoints_3d"]), allow_pickle=False)
            k = r["audio_path"]
            assert k not in pts
            assert (
                np.isfinite(x).all()
                and x.ndim == 4
                and x.shape[1:] == (3 if flock(k) == 2 else 4, 5, 3)
            )
            pts[k] = positions(x)[2].astype("<f4")
    assert set(pts) == set(names)
    ref = waveforms()
    data = {t: [] for t in K}
    for i, packet in enumerate(shards(folder)):
        r = packet["ids"]
        assert np.array_equal(ref["sha"][r], packet["digest"]) and np.array_equal(
            ref["n"][r], packet["n"]
        )
        for t in K:
            data[t].append(packet[t])
    assert i == 224
    for j in range(23):
        assert (
            read(folder / f"note{j:02d}.json")["columns"]["audio"]
            == expected["columns"][str(j)]
        )
    return {k: np.concatenate(v) for k, v in data.items()}, pts, names


def take(all_data, k, whole=False):
    data, pts, names = all_data
    ix = select(k, whole)
    positions = np.array([pts[names[j]] for j in ix])
    x = dict(rows=ix, pos=positions, **{t: data[t][ix] for t in K})
    return x


def finish(x, k, whole=False):
    assert set(x) == set(K) | {"rows", "pos"}
    assert np.array_equal(x["rows"], select(k, whole))
    names = arrays(PATHS)["path"][x["rows"]].astype(str)
    days = np.array([date(n) for n in names])
    files = np.array([source(n) for n in names])
    n = len(names)
    assert all(flock(name) == k for name in names)
    assert np.isfinite(x["pos"]).all()
    assert x["pos"].shape == (n, 3 if k == 2 else 4, 3)
    assert x["q"].shape == (n, 2, 10, 185) and x["s"].shape == (n, 2, 10)
    assert (x["s"] > 0).all() and x["ref"].max() < x["pos"].shape[1]
    result = {k: v for k, v in x.items() if k not in ("q", "s")}
    return dict(
        result, cc=x["q"].astype("f") * x["s"][..., None], files=files, days=days
    )


def load(k):
    return finish(arrays(file(k)), k)


def run(out, record, strict):
    source_data = build(out)
    for k in FLOCKS:
        v = take(source_data, k)
        if record:
            EVIDENCE.mkdir(exist_ok=True, parents=True)
            with file(k).open("xb") as f:
                np.savez_compressed(f, **v)
        old = arrays(file(k))
        assert set(old) == set(v)
        errors = {t: int(np.sum(old[t] != v[t])) for t in old}
        print(k, file(k).stat().st_size, sha(file(k).read_bytes()), errors, flush=True)
        for t in ("pos", "ref", "rows") if not strict else old:
            assert errors[t] == 0
        finish(v, k)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--record", action="store_true")
    a.add_argument("--folder", type=Path, default=PROJECT / "cache" / "benchmark")
    a.add_argument("--require-exact", action="store_true")
    args = a.parse_args()
    run(args.folder, args.record, args.require_exact)
