"""Post hoc check of the integer box arithmetic and metadata-only fallback census."""

from collections import Counter, defaultdict
from functools import lru_cache
import argparse, io
import numpy as np
import pyarrow.parquet as pq
from frames import HERE, SHORT, PROJECT, sha, read, save

SOURCE = "https://github.com/marisbasha/v33da/blob/119b59088cba9b4b873a081152d7bb8bacb21f65/v33da/data/dataset.py"
# These sizes are properties of the camera composites checked in the sample.
AREAS = {"top": (994, 724, 1982, 1292), "back": (994, 0, 1982, 724)}


@lru_cache(None)
def chosen(n):
    assert 0 < n < 100_000
    return np.unique(np.linspace(0, n - 1, num=min(n, 8)).round().astype(int))


def squares(a, view, shift):
    # Reproduce the order of arithmetic in the public clipping rule.
    left, top, w, h = AREAS[view]
    offset = np.array([left, top], a.dtype)
    q = a - offset if shift else a
    assert a.dtype == np.float32 and np.isfinite(a).all()
    lo = (q.min(-2) - np.float32(28)).astype(float)
    hi = (q.max(-2) + np.float32(28)).astype(float)
    half = np.maximum((hi - lo).max(-1), 56)[..., None] * 0.5
    mid = (hi + lo) / 2.0
    tl = np.maximum(mid - half, 0)
    br = np.minimum(mid + half, [w, h])
    allow = (br - tl >= 2).all(-1)
    rect = np.concatenate([tl + offset, br + offset], axis=-1).astype(int)
    return rect, allow


def compare(meta):
    rows = {}
    for k in (1, 2, 5):
        d = read(HERE / f"bp0{k}.measurements.json")
        for q in d.values():
            for i, stem in enumerate(q["source"]):
                rows[stem] = (
                    q["info"][i],
                    {v: entry["rows"][i] for v, entry in q["views"].items()},
                )
    tally = Counter()
    for rec in read(HERE / "videos.json"):
        info, tracks = rows[rec["video_stem"]]
        source = meta[rec["video_path"]]
        i = info["slot"]
        index = chosen(info["actual"])
        assert index.tolist() == info["selected"]
        tally["videos"] += 1
        tally["counts_differ"] += int(info["actual"] != rec["n_frames"])
        for view in AREAS:
            x, y, w, h = AREAS[view]
            data = source[view][index]
            assert len(tracks[view]) == data.shape[1]
            for name in ["subtract", "local"]:
                r, on = squares(data, view, name == "subtract")
                for j, case in enumerate(tracks[view]):
                    good = np.flatnonzero(on[:, j])
                    if len(good):
                        t = good[np.argmin(np.abs(good - i))]
                        coords = r[t, j]
                        kind = "direct" if t == i else "borrowed"
                    else:
                        coords = [x, y, x + w, y + h]
                        kind = "whole"
                    tally["comparisons"] += 1
                    tally["case_differences"] += int(case[name]["case"] != kind)
                    error = int(np.abs(np.array(case[name]["box"]) - coords).max())
                    tally["box_differences"] += int(error != 0)
                    tally["worst_pixels"] = max(tally["worst_pixels"], error)
    return dict(tally)


def all_rows():
    sources = read(PROJECT / "stream/main.json")
    for f in sources["files"]:
        p = SHORT / f["name"]
        assert sha(p.read_bytes()) == f["sha256"]
        cols = ["experiment", "n_frames", "video_path"] + [
            "keypoints_2d_" + v for v in AREAS
        ]
        for r in pq.read_table(p, columns=cols, use_threads=False).to_pylist():
            k = int(r["experiment"][-1])
            n = r["n_frames"]
            a = {}
            for v in AREAS:
                t = np.load(io.BytesIO(r["keypoints_2d_" + v]), allow_pickle=False)
                assert t.shape == (n, 3 if k == 2 else 4, 5, 2)
                a[v] = t
            yield k, r["video_path"], a


def totals():
    wanted = {r["video_path"] for r in read(HERE / "videos.json")}
    keep = {}
    groups = defaultdict(list)
    for k, path, images in all_rows():
        if path in wanted:
            keep[path] = images
        s = chosen(len(images["top"]))
        for v in AREAS:
            groups[k, v, len(s)].append(images[v][s])
    result = defaultdict(Counter)
    for (k, v, n), g in groups.items():
        a = np.stack(g)
        for tag in ["local", "subtract"]:
            r, ok = squares(a, v, tag == "subtract")
            whole = ~ok.any(1)
            part = ~ok & ~whole[:, None, :]
            values = dict(
                clips=len(a),
                track_clips=whole.size,
                times=ok.size,
                direct=int(ok.sum()),
                borrowed=int(part.sum()),
                whole=int(whole.sum()),
                fallback_times=int(whole.sum()) * n,
                some_whole=int(whole.any(-1).sum()),
                all_whole=int(whole.all(-1).sum()),
            )
            assert (
                values["times"]
                == values["direct"] + values["borrowed"] + values["fallback_times"]
            )
            for group in [f"BP0{k}", "all"]:
                result[group + " " + v + " " + tag].update(values)
    assert result["all top local"]["clips"] == 33625
    return dict(
        procedure=SOURCE,
        arithmetic=compare(keep),
        census={s: dict(x) for s, x in sorted(result.items())},
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--record", action="store_true")
    record = a.parse_args().record
    table = totals()
    print(table["arithmetic"])
    for k, v in table["census"].items():
        print(k, v)
    f = HERE / "counts.json"
    if record:
        save(f, table)
    assert read(f) == table
    print(sha(f.read_bytes()))
