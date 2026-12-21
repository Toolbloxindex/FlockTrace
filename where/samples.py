"""Inputs and held references for 3D radio-only evaluation."""

from locate import (
    HERE,
    PROJECT,
    bank,
    landmarks,
    digest,
    ORDER,
    DATE,
    sha,
    read,
    save,
    np,
)
import io
from pathlib import Path
import pyarrow.parquet as pq
from antenna import RAD, one

RAW = PROJECT / "cache" / "ordinary"
BASE = HERE / "records"
CHANNELS = [2, 3, 4, 5, 11, 12, 13, 14]
CAST = [RAD[j] for j in CHANNELS]
CASES = {"pilot": [1], "confirm": [2, 5]}
DAYS = {1: DATE[1][7:], 2: DATE[2][1:], 5: DATE[5][1:]}


def selected(a):
    keep = a[..., CHANNELS]
    assert keep.dtype == np.float32 and np.isfinite(keep).all()
    return keep


def expand(a):
    x = np.zeros((*a.shape[:-1], 21), dtype="f")
    x[..., CHANNELS] = a
    return x


def training(k):
    mark = read(HERE / "inputs.json")["training"][str(k)]
    d = bank(k)
    anchor = landmarks(d["pos"])
    assert sha(anchor.tobytes()) == mark["points"] and digest(d) == mark["source"]
    return dict(pos=d["pos"], eight=selected(d["rf"]), nodes=anchor)


def rows(k, overlap, which):
    # No caller, identity or pose columns in the signal extraction. Match by row number.
    root = PROJECT / "cache" if overlap else RAW
    src = read(PROJECT / ("sources.json" if overlap else "stream/main.json"))["files"]
    cols = ["date", "video_stem", "n_frames"] + (
        ["keypoints_3d"] if which == "pose" else CAST
    )
    for i, r in enumerate(src):
        f = root / Path(r["name"]).name
        assert sha(f.read_bytes()) == r["sha256"]
        q = pq.read_table(
            f,
            use_threads=False,
            columns=cols,
            filters=[("date", "in", DAYS[k]), ("experiment", "=", f"juvExpBP0{k}")],
        )
        for j, t in enumerate(q.to_pylist()):
            t["key"] = i * 1_000_000 + j
            yield t


def arr(z):
    v = np.load(io.BytesIO(z), allow_pickle=False)
    assert v.dtype == np.float32
    return v


def observations(k, overlap=False, which="signal"):
    dates = []
    groups = []
    data = []
    keys = []
    for a in rows(k, overlap, which):
        n = a["n_frames"]
        if which == "pose":
            u = arr(a["keypoints_3d"])
            assert u.shape == (n, len(ORDER[k]), 5, 3)
            z = u[n // 2, ORDER[k], 2]
        else:
            u = np.stack([arr(a[c]) for c in CAST], -1)
            assert u.shape == (len(ORDER[k]), n, 8)
            z = u[:, n // 2]
        dates.append(a["date"])
        groups.append(a["video_stem"])
        keys.append(a["key"])
        data.append(z)
    total = ({1: 330, 2: 1013, 5: 22} if overlap else {1: 3338, 2: 7122, 5: 3800})[k]
    assert len(data) == total and len(set(keys)) == total
    v = np.stack(data)
    if not overlap:
        assert np.isfinite(v).all()
    return dict(
        group=np.array(groups), date=np.array(dates), key=np.array(keys), value=v
    )


def put(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("xb") as handle:
        np.savez_compressed(handle, **d)


def unpacked(p):
    with np.load(p, allow_pickle=False) as f:
        return dict(f)


def same(p, t):
    saved = unpacked(p)
    assert set(saved) == set(t)
    for key, v in t.items():
        assert saved[key].dtype == v.dtype and np.array_equal(
            v, saved[key], equal_nan=v.dtype.kind == "f"
        ), key


def prefix(k, overlap):
    return ("overlap" if overlap else "ordinary") + "-" + str(k)


def pathname(k, overlap, kind):
    return BASE / (prefix(k, overlap) + "." + kind + ".npz")


def train_path(k):
    return BASE / ("learn-" + str(k) + ".npz")


def assemble(k, create, truth=False):
    for overlap in (False, True):
        kind = "pose" if truth else "signal"
        d = observations(k, overlap, kind)
        p = pathname(k, overlap, kind)
        if create:
            put(p, d)
        same(p, d)
        print(
            p.name,
            len(d["date"]),
            len(set(d["group"])),
            int((~np.isfinite(d["value"])).sum()),
            sha(p.read_bytes()),
            flush=True,
        )
    if not truth:
        p = train_path(k)
        a = training(k)
        if create:
            put(p, a)
        same(p, a)
        print(p.name, sha(p.read_bytes()), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "check"])
    opt = parser.parse_args()
    for k in ORDER:
        assemble(k, opt.action == "prepare")
