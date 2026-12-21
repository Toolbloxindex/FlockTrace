"""Build the registered visual-coordinate calibration tables. No caller or sound fields."""

from pathlib import Path
import numpy as np
import sys, io, json, re
from pull import PROJECT, CACHE, INDEX, target, check

sys.path.insert(0, str(PROJECT / "radio"))
from antenna import DATE, CHANNELS, read, sha, one, cached, save
from lookup import radio
from scipy.spatial import cKDTree
import pyarrow.parquet as pq

TRAIN = [0, 1, 3, 4, 5, 6]
TEST = [2]


def archive(day):
    out = []
    base = cached(day)
    for r in read(PROJECT / "stream/main.json")["files"]:
        p = PROJECT / "cache/ordinary" / r["name"]
        assert sha(p.read_bytes()) == r["sha256"]
        for z in pq.read_table(
            p,
            columns=["keypoints_2d_top", "audio_path"],
            filters=[("date", "=", day)],
            use_threads=False,
        ).to_pylist():
            out.append((z["audio_path"], one(z["keypoints_2d_top"])[:, :, 2]))
    assert np.array_equal(base["path"], [s for s, q in out])
    p = np.concatenate([q for s, q in out])
    assert (
        len(p) == len(base["rf"]) and p.shape[1:] == (4, 2) and len(base["rf"]) < 100000
    )
    return base, p


def table(days):
    tags = []
    piles = []
    for j in days:
        base, y = archive(DATE[1][j])
        n = base["length"]
        stem = base["recording"].astype(str)
        assert np.all(n >= 4) and all(re.fullmatch(r"BP_[0-9_-]+", v) for v in stem)
        group = np.arange(len(n)) + len(tags)
        mask = np.arange(len(y)) == np.repeat(n.cumsum() - n + n // 2, n)
        tags.extend(stem)
        piles.append(
            dict(
                pos=y,
                rf=base["rf"],
                clip=np.repeat(group, n),
                center=mask,
                day=np.full(len(y), j, dtype="i1"),
            )
        )
    return dict(
        sources=np.array(tags),
        **{k: np.concatenate([d[k] for d in piles]) for k in piles[0]},
    )


def snapshots(name, days):
    p = CACHE / (name + ".npz")
    CACHE.mkdir(exist_ok=True, parents=True)
    if not p.exists():
        t = table(days)
        with p.open("xb") as g:
            np.savez_compressed(g, **t)
    with np.load(p, allow_pickle=False) as f:
        d = dict(f)
    assert sorted(set(d["day"])) == sorted(days) and d["center"].sum() == len(
        d["sources"]
    )
    return d


def reference():
    return snapshots("mapbank", TRAIN)


def development():
    return snapshots("maptest", TEST)


def original(i):
    import h5py

    path = target(i)
    mark = check(path, i)
    assert INDEX[i][0].endswith(".h5")
    with h5py.File(path, "r") as f:
        g = f["recInfo"].attrs
        n = f["fileInfo"].attrs["nFramesInFile"]
        assert (
            n == 20000
            and g["nSamplesPerFrame"] == 512
            and g["sampleRate_Hz"] == 24414.0625
        )
        rf = np.stack(
            [f["radioFrameSignals/" + key][:] for key in CHANNELS], axis=-1
        ).transpose(1, 0, 2)
        assert len(rf) == n and np.isfinite(rf).all() and rf.dtype == np.float32
        return dict(
            rf=rf,
            tag=np.array(list(g["radioChSenderIds"])),
            color=np.array(list(g["radioChSenderColors"])),
            sender=np.array(list(g["radioChNames"])),
            mark=mark,
        )


def align():
    z = original(14)
    base = cached(DATE[1][2])
    ix = np.flatnonzero(base["recording"] == target(14).stem)
    assert len(ix) == 1
    j = ix[0]
    start = base["length"][:j].sum()
    segment = base["rf"][start : start + base["length"][j]]
    raw = z["rf"]
    match = np.flatnonzero((raw == segment[0]).all((1, 2)))
    assert len(match) == 1
    left = match[0]
    assert np.array_equal(raw[left : left + len(segment)], segment)
    assert left + len(segment) // 2 == int(Path(base["path"][j]).stem.split("_")[-1])
    print(
        "Matched all",
        segment.size,
        "radio observations at",
        left,
        len(segment),
        z["mark"],
    )


if __name__ == "__main__":
    a = reference()
    b = development()
    assert set(a["sources"]).isdisjoint(b["sources"])
    for d in (a, b):
        print(
            len(d["rf"]),
            len(d["sources"]),
            len(np.unique(d["sources"])),
            np.percentile(d["pos"], [0.001, 99.999], axis=(0, 1)),
        )
    align()
