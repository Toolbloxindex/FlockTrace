"""Identify the intervals available after the earlier FlockTrace studies."""

from pathlib import Path
from collections import defaultdict, Counter
import json, sys, argparse
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT / "bench"))
from indexed import PATHS, checked, arrays, sha, read

HIST = HERE / "overlaps.json"
PLAN = HERE / "partition.json"
STUDIES = [
    "stream/anchors.json",
    "stream/events.json",
    "recovery/selection.json",
    "single/files.json",
    "crosscheck/files.json",
    "bench/crosswalk.npz",
]
FLOCKS = [1, 2, 5]


def capture(refresh):
    if refresh:
        sys.path.insert(0, str(PROJECT / "stream"))
        from timeline import times

        table = [r for i in range(23, 28) for r in times(i)]
    else:
        table = read(PROJECT / "cache" / "layout" / "times.json")[33625:]
    assert len(table) == 3784
    return [
        [r["video_stem"], r["event_onset_sec"], r["event_offset_sec"]] for r in table
    ]


def avoid():
    used = {k for r in read(PROJECT / "single/files.json").values() for k in r["files"]}
    used.update(
        x[2]
        for d in read(PROJECT / "crosscheck/files.json").values()
        for e in d["windows"]
        for x in e["short"]
    )
    used.update(
        q["path"]
        for group in read(PROJECT / "stream/events.json").values()
        for q in group
    )
    intervals = defaultdict(list)
    for group in read(PROJECT / "stream/anchors.json")["cases"].values():
        for _, k, a, b in group:
            name = Path(k).stem.rsplit("_", 2)[0]
            intervals[name].append((a - 2.025, b + 2.025))
    for k, a, b in read(HIST):
        intervals[k].append((a - 0.25, b + 0.25))
    for group, t in [("pilot", 2.025), ("confirmation", 0.25)]:
        for r in read(PROJECT / "recovery/selection.json")[group]:
            used.add(r["path"])
            intervals[r["source"]].append((r["onset"] - t, r["offset"] + t))
    return used, intervals


def source(name):
    return Path(name).stem.rsplit("_", 1)[0]


def date(name):
    return source(name).split("_")[1]


def flock(name):
    return int(name.split("/")[1][-1])


def flags():
    used, intervals = avoid()
    d = arrays(PATHS)
    names = checked(d)
    good = []
    for i, k in enumerate(names):
        a, b = d["time"][i].astype(float)
        cuts = intervals[source(k)]
        good.append(k not in used and all(b < u or a > v for u, v in cuts))
    return names, d, np.asarray(good)


def partition():
    names, d, good = flags()
    parts = {}
    for k, n_test in zip(FLOCKS, [8307, 3830, 926], strict=True):
        group = [i for i, name in enumerate(names) if flock(name) == k]
        days = sorted({date(names[i]) for i in group})
        early = [i for i in group if good[i] and date(names[i]) == days[0]]
        test = [i for i in group if good[i] and date(names[i]) > days[0]]
        old = set(source(names[i]) for i in group if not good[i])

        def key(i):
            return sha(("FlockTrace calibration v1|" + names[i]).encode())

        fit = sorted(early, key=key)[:512]
        describe = lambda ii: dict(
            n=len(ii),
            files=len({source(names[i]) for i in ii}),
            by_day=dict(Counter(date(names[i]) for i in ii)),
            listed=sum(int(d["size"][i] > 0) for i in ii),
            in_previously_touched_file=sum(source(names[i]) in old for i in ii),
        )
        assert (
            len(fit) == 512
            and len(test) == n_test
            and not {source(names[i]) for i in fit}.intersection(
                source(names[i]) for i in test
            )
        )
        parts[str(k)] = dict(
            calibrate=fit,
            test=test,
            n_total=len(group),
            eligible_first_day=len(early),
            fit_stats=describe(fit),
            test_stats=describe(test),
        )
    return parts


def save(p, v):
    with p.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(v, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    p.add_argument("--refresh", action="store_true")
    a = p.parse_args()
    if a.record or a.refresh:
        overlaps = capture(a.refresh)
        if a.record:
            save(HIST, overlaps)
        assert overlaps == read(HIST)
    plans = partition()
    if a.record:
        save(PLAN, plans)
    assert read(PLAN) == plans
    for k, r in plans.items():
        print(k, r["fit_stats"], r["test_stats"])
