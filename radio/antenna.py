"""Committed-archive radio features without reading caller identity."""

from pathlib import Path
import numpy as np
import tempfile
import pyarrow.parquet as pq
import json, io, hashlib

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
CACHE = PROJECT / "cache" / "ordinary"
DATA = PROJECT / "cache" / "radiotables"
DATE = {
    1: ["2021-07-31"] + ["2021-08-%02d" % j for j in range(1, 10)],
    2: ["2022-05-%02d" % j for j in range(24, 27)],
    5: ["2023-07-%02d" % j for j in range(10, 13)],
}
CHANNELS = (
    ["frq", "thetaS"]
    + ["theta" + v for v in "ABCD"]
    + [w + v for w in ["phi", "powR", "powN"] for v in "ABCDM"]
)
RAD = ["radio_" + s for s in CHANNELS]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def save(p, v):
    with p.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(v, f, allow_nan=False, indent=2, sort_keys=True)
        f.write("\n")


def read(p):
    return json.loads(p.read_bytes())


def one(d):
    x = np.load(io.BytesIO(d), allow_pickle=False)
    assert x.dtype == np.float32 and np.isfinite(x).all()
    return x


def raw(day):
    assert day in sum(DATE.values(), [])
    for item in read(PROJECT / "stream/main.json")["files"]:
        p = CACHE / item["name"]
        assert sha(p.read_bytes()) == item["sha256"]
        cols = ["n_frames", "video_stem", "audio_path", "keypoints_3d"] + RAD
        for r in pq.read_table(
            p, columns=cols, filters=[("date", "=", day)], use_threads=False
        ).to_pylist():
            x = one(r["keypoints_3d"])
            z = np.stack([one(r[c]) for c in RAD], axis=-1).transpose(1, 0, 2)
            assert x.shape == (r["n_frames"], x.shape[1], 5, 3) and z.shape == (
                len(x),
                x.shape[1],
                21,
            )
            yield r["audio_path"], r["video_stem"], x, z


def cached(day):
    assert day in sum(DATE.values(), [])
    f = DATA / (day + ".npz")
    DATA.mkdir(exist_ok=True, parents=True)
    if not f.exists() or f.stat().st_size == 0:
        a, s, x, z = zip(*raw(day))
        assert len(set(a)) == len(a)
        with tempfile.NamedTemporaryFile(
            dir=DATA, prefix="frame-", suffix=".npz", delete=False
        ) as h:
            tmp = Path(h.name)
            np.savez_compressed(
                h,
                path=np.array(a),
                recording=np.array(s),
                length=np.array(list(map(len, x))),
                pose=np.concatenate(x),
                rf=np.concatenate(z),
            )
        if f.exists() and f.stat().st_size != 0:
            raise FileExistsError(day)
        tmp.replace(f)
    t = np.load(f, allow_pickle=False)
    return {k: t[k] for k in t.files}


def features(x):
    theta = np.deg2rad(x[..., 2:6].astype(float))
    z = np.exp(1j * theta)
    i, j = np.triu_indices(4, 1)
    w = z[..., i] * z[..., j].conj()
    p = x[..., 11:15].astype(float)
    return dict(
        phase=np.concatenate([w.real, w.imag], -1),
        absolute=np.concatenate([z.real, z.imag], -1),
        power=p,
        demean=p - p.mean(-1, keepdims=True),
        all_power=x[..., 11:21],
        frequency=x[..., 0:1],
    )


def mid(d):
    center = np.cumsum(d["length"]) - (d["length"] + 1) // 2
    return d["pose"][center, :, 2], features(d["rf"][center])
