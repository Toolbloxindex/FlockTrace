"""Frozen visual check of backpack appearance at the supplied track coordinates."""

from pick import HERE, MAN, PROJECT
from signal_test import deltas, run, read, sha, save, opponent
import numpy as np
import argparse

LOCK = HERE / "manifest.json"


def hashes():
    keys = [
        "colors/" + z
        for z in ["PROTOCOL.md", "pick.py", "files.json", "signal_test.py", "audit.py"]
    ]
    keys += [
        "vision/frames.py",
        "vision/listing.py",
        "vision/choose.py",
        "vision/videos.json",
        "stream/main.json",
        "sample/files.json",
    ]
    return {f: sha((PROJECT / f).read_bytes()) for f in keys}


def guard(part):
    assert (
        read(LOCK) == hashes()
        and sha(LOCK.read_bytes())
        in read(HERE / (part + ".lock.json"))["snapshot"]["command"]
    )
    data = read(MAN)
    assert len({r["video_stem"] for r in data}) == 120
    assert len({r["sha"] for r in data}) == 120
    return [r for r in data if r["group"] == part]


def one(rows):
    assert len(rows) == 24
    k = rows[0]["k"]
    out = {}
    gates = {}
    for color in deltas(rows[0], "mark"):
        a, b = [
            np.array([deltas(r, part)[color] for r in rows])
            for part in ["mark", "beak"]
        ]
        out[color] = dict(
            n=len(rows),
            median=float(np.median(a)),
            positive=int(sum(a > 0)),
            better=int(sum(a > b)),
            other=float(np.median(b)),
            min=float(a.min()),
            max=float(a.max()),
        )
        v = out[color]
        gates[color] = v["positive"] >= 20
        if color == "yellow":
            gates[color] = v["positive"] >= 21
            gates["magnitude"] = v["median"] >= 25
            gates["location"] = v["better"] >= 20 and abs(v["other"]) <= 12
    assert set(out) == {"red", "yellow" if k == 5 else "blue"}
    return dict(scores=out, gates=gates)


def score(rows, part):
    z = {}
    for d in rows:
        key = d["day"] if d["k"] == 5 else "BP0" + str(d["k"])
        z.setdefault(key, []).append(d)
    assert len(z) == (3 if part == "pilot" else 2)
    result = {k: one(v) for k, v in sorted(z.items())}
    return dict(
        groups=result,
        decision="PASS"
        if all(all(x["gates"].values()) for x in result.values())
        else "STOP",
    )


def process(stage, part):
    points = np.array(
        [[[255, 0, 0], [0, 0, 255], [240, 240, 0], [240, 240, 240]]], dtype="u1"
    )
    assert np.array_equal(opponent(points)[0].max(axis=0), [255, 255, 240])
    assert np.array_equal(opponent(points)[0, -1], [0, 0, 0])
    rows = guard(part)
    p = HERE / (part + ".json")
    if stage == "score":
        measure = read(p)["measurements"]
    else:
        measure = run(rows)
    assert [r["path"] for r in measure] == [r["video_path"] for r in rows]
    z = score(measure, part)
    out = dict(measurements=measure, **z)
    if stage == "record":
        save(p, out)
    assert out == read(p)
    print(z, sha(p.read_bytes()), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage", choices=["freeze", "record", "check", "score"])
    a.add_argument("part", choices=["pilot", "confirm"], nargs="?", default="pilot")
    args = a.parse_args()
    if args.stage == "freeze":
        save(LOCK, hashes())
        print(sha(LOCK.read_bytes()))
    else:
        process(args.stage, args.part)
