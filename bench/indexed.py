"""Crosswalk by verified path. Original and padded releases have distinct row orders."""

import json, re, hashlib, sys, argparse
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT / "recovery"))
from crop import span

PATHS = HERE / "crosswalk.npz"
HASHES = HERE / "waveforms.npz"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def arrays(p):
    with np.load(p, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def checked(d):
    assert set(d) == {"path", "time", "size", "legacy"}
    names = d["path"].astype(str).tolist()
    assert len(names) == len(set(names)) == 33625
    assert all(
        re.fullmatch(r"audio/juvExpBP0[125]/BP_[0-9_-]+\.wav", name) for name in names
    )
    assert d["time"].shape == (33625, 2) and np.isfinite(d["time"]).all()
    assert np.array_equal(np.sort(d["legacy"]), np.arange(33625))
    assert (
        d["size"].shape == (33625,)
        and np.sum(d["size"] > 0) == 25806
        and np.min(d["size"]) == 0
    )
    parts = read(HERE / "parts.json")
    for s in parts:
        a = s["base"]
        section = names[a : a + s["rows"]]
        assert (
            sha(("\n".join(p[:-4] + "_p2000.wav" for p in section)).encode())
            == s["paths"]
        )
    return names


def build(refresh=False):
    from selectors_finch import list_rows
    from listing import ORD, BIRDS, index, dataset
    import pyarrow.parquet as pq

    locations = list_rows(refresh)
    specs = {}
    for group in BIRDS:
        specs.update(index(group, False))
    legacy = {}
    for rec in dataset(False)["files"]:
        p = ORD / rec["name"]
        assert sha(p.read_bytes()) == rec["sha256"]
        for u in pq.read_table(
            p,
            columns=["audio_path", "video_stem", "date", "experiment", "audio"],
            use_threads=False,
        ).to_pylist():
            assert u["audio"] is None and u["audio_path"] not in legacy
            legacy[u["audio_path"]] = (len(legacy), u)
    names = []
    times = []
    sizes = []
    ids = []
    for name, r in locations:
        j, s = legacy[name]
        assert all(r[k] == s[k] for k in ["video_stem", "date", "experiment"])
        assert Path(name).stem.rsplit("_", 1)[0] == r["video_stem"]
        ids.append(j)
        names.append(name)
        times.append([r["event_onset_sec"], r["event_offset_sec"]])
        sizes.append(specs.get(name, (0,))[0])
    assert len(legacy) == len(names) and not (set(specs) - set(names))
    d = dict(
        path=np.asarray(names, dtype="S"),
        time=np.asarray(times, dtype="<f4"),
        size=np.asarray(sizes, dtype="<i4"),
        legacy=np.asarray(ids, dtype="<i4"),
    )
    assert np.array_equal(d["time"], times)
    checked(d)
    return d


def digests(rows):
    assert len(rows) == 33625
    return dict(
        sha=np.stack([np.frombuffer(bytes.fromhex(r[0]), np.uint8) for r in rows]),
        n=np.array([r[3:] for r in rows], dtype="<i4"),
    )


def waveforms():
    d = arrays(HASHES)
    assert d["sha"].shape == (33625, 32) and d["n"].shape == (33625, 2)
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    p.add_argument("--refresh", action="store_true")
    a = p.parse_args()
    d = build(a.refresh)
    if a.record:
        with PATHS.open("xb") as f:
            np.savez_compressed(f, **d)
    prior = arrays(PATHS)
    assert all(np.array_equal(d[k], prior[k]) for k in d)
    print(
        "Rows",
        len(d["path"]),
        "same ordinal",
        sum(int(i == j) for i, j in enumerate(d["legacy"])),
        "absent",
        np.sum(d["size"] == 0),
        sha(PATHS.read_bytes()),
    )


if __name__ == "__main__":
    main()
