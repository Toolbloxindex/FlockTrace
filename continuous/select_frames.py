"""Select color landmark data with no overlap in source files between folds."""

import sys, collections
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT / "vision"))
from frames import save, read, sha, rows
from choose import EXCLUDE
from listing import listing

P = HERE / "frames.json"
SAMPLES = {
    "learn": {"2021-07-31": 160, "2021-08-01": 160, "2021-08-03": 160},
    "tune": {"2021-08-02": 72},
    "held": {"2021-08-0" + str(j): 42 for j in range(4, 9)},
}


def hash_key(s):
    return sha(("aviary-detector1|" + str(s)).encode("utf-8"))


def pick():
    d = listing(1)
    roots = read(PROJECT / "vision/videos.json") + read(PROJECT / "colors/files.json")
    excluded = {r["video_stem"] for r in roots}
    excluded.update(EXCLUDE)
    excluded.update(
        Path(r["path"]).stem.rsplit("_", 1)[0]
        for r in read(PROJECT / "sample/files.json")
        if r["path"].endswith(".wav")
    )
    excluded.update(Path(r[0]).stem for r in read(HERE / "directory.json"))
    res = read(PROJECT / "silent/pilot.pairs.json")
    excluded.update(r["stem"] for t in res for r in t)
    also = {
        r["name"]
        for kind in ["train", "tune"]
        for t in read(PROJECT / "silent" / (kind + ".pairs.json"))
        for r in t
    }
    rec = collections.defaultdict(list)
    for r in rows():
        p = r["video_path"]
        if (
            p not in d
            or r["video_stem"] in excluded
            or p in also
            or not 4 <= r["n_frames"] <= 16
            or d[p]["size"] > 1300000
        ):
            continue
        rec[r["date"]].append(
            dict(stem=r["video_stem"], day=r["date"], n=r["n_frames"], name=p, **d[p])
        )
    out = {}
    for part, by in SAMPLES.items():
        subset = []
        for date, num in by.items():
            pos = collections.Counter()
            candidates = []
            for row in sorted(rec[date], key=lambda r: hash_key(r["name"])):
                f = row["stem"]
                candidates.append((pos[f], hash_key(f), row))
                pos[f] += 1
            q = [r for a, b, r in sorted(candidates)[:num]]
            assert len(q) == num
            subset += q
        out[part] = sorted(subset, key=lambda r: hash_key("order" + r["name"]))
        print(
            part,
            len(subset),
            len({r["stem"] for r in subset}),
            sum(r["size"] for r in subset),
        )
    union = [r for t in out.values() for r in t]
    assert len({r["sha"] for r in union}) == len(union)
    return out


if __name__ == "__main__":
    data = pick()
    if not P.exists():
        save(P, data)
    assert read(P) == data
    print(sha(P.read_bytes()))
