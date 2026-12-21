"""Identify matched examples in the camera and color studies for display."""

from pathlib import Path
import numpy as np
import sys, hashlib, io, json, re
from collections import Counter
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
CACHE = PROJECT / "cache"
SAMPLES = PROJECT / "where" / "records"
RADIO = PROJECT / "radio"
FIELDS = ["radio_" + s + c for s in ("theta", "powR") for c in "ABCD"]
EYES = PROJECT / "vision" / "videos.json"
COLORS = PROJECT / "colors" / "files.json"
META = PROJECT / "stream" / "main.json"
CLIPS = HERE / "gallery.json"
ORDER = {1: [0, 1, 2, 3], 2: [0, 1, 2], 5: [0, 1, 3, 2]}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(p, doc):
    with p.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def arrays(p):
    with np.load(p, allow_pickle=False) as h:
        return dict(h)


def unpack(b):
    return np.load(io.BytesIO(b), allow_pickle=False)


def measurements(group, fn):
    r = SAMPLES / f"ordinary-{group}.signal.npz"
    q = arrays(r)
    mask = q["date"]
    ix = {}
    perday = Counter()
    for i, rec in enumerate(zip(q["key"], mask)):
        key, d = rec
        ix[key] = (i, perday[d])
        perday[d] += 1
    cols = [
        "video_path",
        "audio_path",
        "date",
        "video_stem",
        "n_frames",
        "keypoints_3d",
        "keypoints_2d_top",
        "keypoints_2d_back",
    ] + FIELDS
    for j, obj in enumerate(read(META)["files"]):
        if not (q["key"] // 1_000_000 == j).any():
            continue
        f = CACHE / "ordinary" / obj["name"]
        assert sha(f.read_bytes()) == obj["sha256"]
        filters = [
            ("date", "in", sorted(set(mask.tolist()))),
            ("experiment", "=", f"juvExpBP0{group}"),
        ]
        names = pq.read_table(
            f, use_threads=False, columns=["video_path"], filters=filters
        )["video_path"].to_pylist()
        loc = {h: b for b, h in enumerate(names) if h in fn}
        if not loc:
            continue
        assert len(loc) == len(set(loc))
        for t in pq.read_table(
            f,
            use_threads=False,
            columns=cols,
            filters=[("video_path", "in", list(loc))],
        ).to_pylist():
            h = t["video_path"]
            i, iday = ix[j * 1_000_000 + loc[h]]
            assert q["group"][i] == t["video_stem"]
            assert q["date"][i] == t["date"]
            x = np.stack([unpack(t[c]) for c in FIELDS], -1).transpose(1, 0, 2)
            assert np.array_equal(x[len(x) // 2], q["value"][i])
            xyz, top, back = [
                unpack(t["keypoints_" + v])[:, ORDER[group]]
                for v in ["3d", "2d_top", "2d_back"]
            ]
            assert len(x) == len(xyz) == len(top) == len(back) == t["n_frames"]
            yield h, (i, iday, x, xyz, top, back)


def assignment(day, ix, xyz):
    f = RADIO / "forecasts"
    pred = arrays(f / ("guess-" + day + ".npz"))
    scene = arrays(f / ("day-" + day + ".npz"))
    n = len(xyz)
    y = xyz[n // 2, :, 2]
    candidates = scene["pos"][ix]
    loc = np.linalg.norm(y[:, None] - candidates[None], axis=-1)
    actual = loc.argmin(1)
    assert (loc.min(1) == 0).all() and len(set(actual)) == len(actual)
    result = {"actual": actual.tolist()}
    for key in [
        "joint",
        "boost_bones",
        "tree_source",
        "tree_local",
        "roll_between",
        "net_power",
        "net_phase",
    ]:
        j = pred["method"].tolist().index(key)
        result[key] = pred["assignment"][ix, j].tolist()
    return result


def index_audio(group):
    p = CACHE / "ordinary" / f"juvExpBP0{group}.json"
    if not p.exists():
        raise FileNotFoundError(
            "Run the optional inventory in recovery/listing.py first"
        )
    return {f["path"]: (f["size"], f["lfs"]["oid"]) for f in read(p)}


def pool():
    rows = read(EYES) + read(COLORS)
    for k in ORDER:
        index = index_audio(k)
        source = {
            r["video_path"]: r for r in rows if r["k"] == k and r["audio_path"] in index
        }
        for name, (i, iday, x, xyz, top, back) in measurements(k, source):
            r = source[name]
            size, tag = index[r["audio_path"]]
            out = {
                d: r[d]
                for d in [
                    "audio_path",
                    "date",
                    "k",
                    "n_frames",
                    "sha",
                    "size",
                    "video_path",
                    "video_stem",
                ]
            }
            out.update(audio_sha=tag, audio_size=size, position=i, assignment=iday)
            yield out, x, xyz, top, back


def listing():
    entries = []
    for k in ORDER:
        net = arrays(PROJECT / "where" / "predictions" / f"g{k}-network.npz")
        meta = arrays(SAMPLES / f"ordinary-{k}.pose.npz")
        for r, x, y, top, back in available[k]:
            i = r["position"]
            j = r["assignment"]
            points = y[len(y) // 2, :, 2]
            assert np.array_equal(points, meta["value"][i])
            e = np.linalg.norm(net["joint"][i] - points, axis=1)
            a = assignment(r["date"], j, y)
            tilt = np.linalg.norm(y[-1] - y[0], axis=-1)
            spread = np.linalg.norm(points[:, None] - points[None], axis=-1)[
                np.triu_indices(len(points), 1)
            ].min()
            entries.append(
                dict(
                    source=r,
                    index=len(entries),
                    motion=int(tilt.max()),
                    near=int(spread),
                    identified=a["joint"] == a["actual"],
                    optical=a["boost_bones"] == a["actual"],
                    winners=int((e <= 50).sum()),
                    errors=e.round(1).tolist(),
                    worst=float(e.max()),
                    local=(CACHE / "ordinary" / "waves" / r["audio_sha"]).exists(),
                )
            )
    for v in entries:
        x = v["source"]
        print(
            v["index"],
            x["date"],
            x["n_frames"],
            v["motion"],
            v["near"],
            int(v["identified"]),
            int(v["optical"]),
            int(v["local"]),
            v["errors"],
        )


if __name__ == "__main__":
    available = {k: [] for k in ORDER}
    for t in pool():
        available[t[0]["k"]].append(t)
    listing()
