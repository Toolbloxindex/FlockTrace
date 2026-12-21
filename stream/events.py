"""Identify off-centre calls in release timings. Never use row order to link versions."""

from pathlib import Path
import sys, json, collections, argparse
import numpy as np
from timeline import times, get, FILES, C, ROOT
from layout import layout

sys.path.insert(0, str(ROOT.parent))
from split import groups, select, decode
from source import save, sha
from ordinary import MANIFEST as INDEX, DATA
import pyarrow.parquet as pq

PARTS = ["train", "tune", "pilot", "bp02"]
SIZES = dict(
    train=(2429, 103, 762),
    tune=(383, 19, 105),
    pilot=(524, 26, 158),
    bp02=(1820, 113, 631),
)


def files():
    for s in INDEX["files"]:
        p = DATA / s["name"]
        assert sha(p) == s["sha256"]
        yield p


def read_index():
    v = []
    for i in range(28):
        t = times(i)
        if i < 23:
            a = get(i, ["audio_path"])
            for row, entry in zip(t, a, strict=True):
                path = entry["audio_path"]
                assert path.endswith("_p2000.wav")
                row["original"] = path[:-10] + ".wav"
        v.extend(t)
    check = {}
    for p in files():
        for r in pq.read_table(p, columns=["audio_path", "video_stem"]).to_pylist():
            check[r["audio_path"]] = r["video_stem"]
    assert len(v) == 33625 + 3784 and len(check) == 33625
    assert len({r["original"] for r in v[:33625]}) == 33625
    assert all(check[r["original"]] == r["video_stem"] for r in v[:33625])
    return v


def bounds(r):
    return r["event_onset_sec"], r["event_offset_sec"]


def assign(v):
    ts = collections.defaultdict(list)
    calls = collections.defaultdict(list)
    for i, r in enumerate(v):
        (calls if i < 33625 else ts)[r["video_stem"]].append((*bounds(r), i))
    part = {s: g for g in PARTS + ["bp05"] for _, s in groups(g)}
    assert set(ts) == set(part)
    for tag in PARTS:
        check = {
            x["audio_path"].replace("_p10.wav", "_p2000.wav"): (
                x["video_stem"],
                bounds(x),
            )
            for x in select(
                tag, ["video_stem", "audio_path", "event_onset_sec", "event_offset_sec"]
            )
        }
        paired = [r for r in v[33625:] if part[r["video_stem"]] == tag]
        assert len(check) == len(paired)
        for r in paired:
            assert check[r["audio_path"]] == (r["video_stem"], bounds(r))
    targets = {k: {} for k in PARTS}
    for s, indices in ts.items():
        key = part[s]
        if key not in PARTS:
            continue
        for a, b, i in calls[s]:
            gap, j = min((max(t - b, a - h), k) for t, h, k in indices)
            begin, end = bounds(v[j])
            if not (
                0.20 <= gap <= 1.8
                and b - a >= 0.040
                and a >= begin - 1.85
                and b <= end + 1.85
            ):
                continue
            targets[key].setdefault(j - 33625, []).append(i)
    for k, target in targets.items():
        size = (
            sum(map(len, target.values())),
            len({v[j + 33625]["video_stem"] for j in target}),
            len(target),
        )
        assert size == SIZES[k], (k, size)
    return targets


def produce():
    t = read_index()
    ix = assign(t)
    release = []
    for item in FILES["files"][23:]:
        release.append(dict(**item, n=layout(item).num_rows))
    assert sum(r["n"] for r in release) == 3784
    meta = {
        "source": FILES["source"],
        "revision": FILES["revision"],
        "shards": release,
        "cases": {},
    }
    matches = {}
    for part in PARTS:
        cases = []
        for j in sorted(ix[part]):
            r = t[33625 + j]
            cases.append([j, r["audio_path"], *bounds(r)])
            matches[str(j)] = [
                dict(
                    row=i,
                    path=t[i]["original"],
                    source=r["video_stem"],
                    date=r["date"],
                    a=bounds(t[i])[0],
                    b=bounds(t[i])[1],
                )
                for i in ix[part][j]
            ]
        meta["cases"][part] = cases
    return meta, matches


def rows(anchors, matches, part):
    # Filter by precommitted identity before converting any label or pose to Python.
    take = {r["path"]: r for j, *_ in anchors["cases"][part] for r in matches[str(j)]}
    assert len(take) == SIZES[part][0]
    records = {}
    for p in files():
        z = pq.read_table(
            p,
            columns=["audio_path", "video_stem", "vocalizer_idx", "keypoints_3d"],
            filters=[("audio_path", "in", list(take))],
            use_threads=False,
        )
        for r in z.to_pylist():
            path = r["audio_path"]
            assert (
                path in take
                and path not in records
                and r["video_stem"] == take[path]["source"]
            )
            kp = decode(r["keypoints_3d"])
            assert kp.shape[1:] == (3 if part == "bp02" else 4, 5, 3)
            # Fixed median of the beak marker, in millimetres.
            xyz = np.median(kp[:, :, 0, :].astype(float), axis=0)
            duty = int(r["vocalizer_idx"])
            assert np.isfinite(xyz).all() and 0 <= duty < len(xyz)
            records[path] = (xyz, duty)
    assert set(take) == set(records)
    return records


def labels(anchors, matches, part):
    z = rows(anchors, matches, part)
    out = {}
    for j, path, start, end in anchors["cases"][part]:
        entries = []
        for event in matches[str(j)]:
            xyz, y = z[event["path"]]
            entries.append(
                [
                    round(event["a"] - start, 6),
                    round(event["b"] - start, 6),
                    *np.round(xyz[y], 3).tolist(),
                ]
            )
        out[str(j)] = entries
    return out


def paths():
    return json.loads((ROOT / "anchors.json").read_bytes()), json.loads(
        (ROOT / "events.json").read_bytes()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "check", "targets"])
    arg = parser.parse_args().stage
    if arg in ("prepare", "check"):
        a, m = produce()
        if arg == "prepare":
            assert not (ROOT / "anchors.json").exists()
            save(ROOT / "anchors.json", a)
            save(ROOT / "events.json", m)
        assert paths() == (a, m)
        print("Cases", SIZES)
    if arg in ("targets", "check"):
        a, m = paths()
        z = {k: labels(a, m, k) for k in ("train", "tune")}
        p = ROOT / "development.json"
        if arg == "targets":
            assert not p.exists()
            save(p, z)
        assert json.loads(p.read_bytes()) == z
        print(sha(p), p.stat().st_size)


if __name__ == "__main__":
    main()
