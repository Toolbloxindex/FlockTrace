"""Choose nonoverlapping pairs from the same file with different callers, equal frame counts."""

from pathlib import Path
from collections import Counter, defaultdict
import argparse, sys
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT / "vision"))
from frames import read, save, sha, rows
from choose import EXCLUDE
from listing import listing

FOLDERS = ["train", "tune", "pilot", "transfer", "extra"]
SPLIT = {
    "train": ["2021-07-31", "2021-08-01", "2021-08-02", "2021-08-03"],
    "tune": ["2021-08-04"],
    "pilot": ["2021-08-05", "2021-08-06", "2021-08-07", "2021-08-08"],
    "transfer": ["2022-05-24", "2022-05-25", "2022-05-26"],
    "extra": ["2023-07-10", "2023-07-11", "2023-07-12"],
}
LIMITS = {
    "train": [200] * 4,
    "tune": [76],
    "pilot": [80, 80, 65, 28],
    "transfer": [120, 100, 100],
    "extra": [62, 35, 32],
}
DAYS = {d: k for k, days in SPLIT.items() for d in days}


def key(s):
    return sha(("FlockTrace silent v1|" + str(s)).encode())


def file(name):
    return HERE / (name + ".pairs.json")


def labels():
    q = np.load(PROJECT / "bench" / "crosswalk.npz", allow_pickle=False)
    y = np.load(PROJECT / "history" / "labels.npz", allow_pickle=False)
    assert (
        sha(np.column_stack([y["before"], y["current"]]).tobytes())
        == read(PROJECT / "history" / "comparison.json")["sha256"]
    )
    return q["path"].astype(str), q["time"].astype(float), y["current"]


def pairs():
    excluded = EXCLUDE | {
        x["video_stem"]
        for f in ["vision/videos.json", "colors/files.json"]
        for x in read(PROJECT / f)
    }
    excluded |= {
        Path(r["path"]).stem.rsplit("_", 1)[0]
        for r in read(PROJECT / "sample/files.json")
        if r["path"].endswith(".wav")
    }
    names, times, y = labels()
    ids = {s: i for i, s in enumerate(names)}
    available = {k: listing(k) for k in (1, 2, 5)}
    by = defaultdict(list)
    for r in rows():
        k = int(r["experiment"][-1])
        stem = r["video_stem"]
        if r["date"] not in DAYS or stem in excluded or not 5 <= r["n_frames"] <= 15:
            continue
        x = available[k].get(r["video_path"])
        if x is None or x["size"] > 1_200_000:
            continue
        v = dict(
            row=ids[r["audio_path"]],
            k=k,
            day=r["date"],
            stem=stem,
            n=r["n_frames"],
            name=r["video_path"],
            **x,
        )
        by[v["day"], stem, v["n"]].append(v)
    # Greedy matching between the two most populous remaining tracks in each
    # recording and length stratum. Hashes determine within-track order and ties.
    raw = defaultdict(list)
    for (day, stem, n), lst in sorted(by.items()):
        bucket = defaultdict(list)
        for t in sorted(lst, key=lambda u: key(u["name"])):
            bucket[int(y[t["row"]])].append(t)
        while True:
            ok = sorted(
                [g for g, v in bucket.items() if v],
                key=lambda g: (-len(bucket[g]), key(bucket[g][-1]["name"])),
            )
            if len(ok) < 2:
                break
            a = bucket[ok[0]].pop()
            q = times[a["row"]]

            def gap(d):
                p = times[d["row"]]
                return max(q[0] - p[1], p[0] - q[1])

            feasible = [
                (g, j)
                for g in ok[1:]
                for j in reversed(range(len(bucket[g])))
                if gap(bucket[g][j]) >= 0.5
            ]
            if not feasible:
                continue
            g, j = feasible[0]
            b = bucket[g].pop(j)
            raw[day, stem].append(sorted([a, b], key=lambda u: key("time" + u["name"])))
    selected = {}
    seen = set()
    for part in FOLDERS:
        selected[part] = []
        for day, count in zip(SPLIT[part], LIMITS[part], strict=True):
            cand = []
            for (d, s), all_pairs in raw.items():
                if day != d:
                    continue
                for rank, p in enumerate(
                    sorted(all_pairs, key=lambda q: key("order" + q[0]["name"]))
                ):
                    cand.append((rank, key("file" + s), p))
            take = [p for _, _, p in sorted(cand)[:count]]
            vv = [r for p in take for r in p]
            files = Counter(p[0]["stem"] for p in take)
            print(
                part,
                day,
                len(cand),
                len(take),
                len(files),
                max(files.values(), default=0),
                sum(v["size"] for v in vv),
                flush=True,
            )
            assert all(y[a["row"]] != y[b["row"]] for a, b in take)
            assert len({v["sha"] for v in vv}) == len(vv)
            assert not seen.intersection(files)
            seen.update(files)
            selected[part].extend(take)
        assert len(selected[part]) >= 60
    return selected


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage", choices=["preview", "record", "check"])
    mode = a.parse_args().stage
    x = pairs()
    print(
        "Totals",
        sum(len(p) for p in x.values()),
        sum(v["size"] for p in x.values() for pair in p for v in pair),
    )
    for part, q in x.items():
        if mode == "record":
            save(file(part), q)
        if mode != "preview":
            assert q == read(file(part))
            print(part, len(q), sha(file(part).read_bytes()))
