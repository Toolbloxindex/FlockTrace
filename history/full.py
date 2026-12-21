"""Explore sensitivity to public versions and audio coverage. These are post hoc scores."""

import argparse, sys
import numpy as np
from prior import HERE, PROJECT, read, save, sha

sys.path.insert(0, str(PROJECT / "calibrate"))
from tables import build, take, finish
from forecast import verify, value, METHODS

PRED = HERE / "historical.npz"
TABLE = HERE / "historical.json"


def derive():
    verify()
    source = build(PROJECT / "cache" / "benchmark")
    systems = read(PROJECT / "calibrate" / "forecasts" / "configuration.json")
    names = METHODS + ["source_only", "offsets", "adapted"]
    out = np.full((33625, len(names)), -1, dtype="i1")
    for k in [1, 2, 5]:
        b = finish(take(source, k, True), k, True)
        rows = b["rows"]
        out[rows, : len(METHODS)] = b["ref"]
        for i in range(0, len(rows), 512):
            sl = slice(i, i + 512)
            a = b["cc"][sl]
            p = b["pos"][sl]
            src = np.mean(
                [
                    value(a, p, cal["joint"])
                    for j, cal in systems.items()
                    if j != str(k)
                ],
                axis=0,
            )
            off = value(a, p, systems[str(k)]["offset"])
            full = value(a, p, systems[str(k)]["joint"])
            out[rows[sl], len(METHODS) :] = np.column_stack(
                [v.argmax(1) for v in [src, off, full]]
            )
        frozen = np.load(
            PROJECT / "calibrate" / f"forecasts/bp0{k}.output.npz", allow_pickle=False
        )
        for t in METHODS + ["foreign", "adaptive"]:
            idx = names.index(t) if t in METHODS else -3 if t == "foreign" else -1
            assert np.array_equal(
                frozen["calls"][:, frozen["names"].tolist().index(t)],
                out[frozen["rows"], idx],
            )
        print(k, len(rows), "sealed subset choices verified", flush=True)
    assert np.all((out >= 0) & (out <= 3))
    return dict(predictions=out, methods=np.array(names))


def stats(x, y):
    good = x == y[:, None]
    return dict(
        n=len(y),
        support=np.bincount(y, minlength=4).tolist(),
        correct=good.sum(0).tolist(),
        macro=np.mean([good[y == i].mean(0) for i in np.unique(y)], axis=0)
        .round(8)
        .tolist(),
    )


def evaluate(data):
    pred = data["predictions"]
    name = data["methods"].tolist()
    cross = np.load(PROJECT / "bench" / "crosswalk.npz", allow_pickle=False)
    names = cross["path"].astype(str)
    birds = np.array([int(p.split("/")[1][-1]) for p in names])
    y = np.load(HERE / "labels.npz", allow_pickle=False)
    assert (
        sha(np.column_stack([y["before"], y["current"]]).tobytes())
        == read(HERE / "comparison.json")["sha256"]
    )
    avail = cross["size"] > 0
    day = np.array([s.split("_")[1] for s in names])
    out = {}
    assert pred.shape == (33625, len(name))
    for k in [1, 2, 5]:
        part = birds == k
        assert pred[part].max() < (3 if k == 2 else 4)
        fits = read(PROJECT / "calibrate" / "partition.json")[str(k)]["calibrate"]
        masks = dict(
            all=part,
            listed=part & avail,
            recovered=part & ~avail,
            exclude_fitting=part & ~np.isin(np.arange(len(names)), fits),
        )
        for t in np.unique(day[part]):
            masks[t] = part & (day == t)
        d = {}
        for tag, z in masks.items():
            if not z.any():
                continue
            d[tag] = {v: stats(pred[z], y[v][z]) for v in ("current", "before")}
        out[str(k)] = d
        for tag in ["all", "listed", "recovered", "exclude_fitting"]:
            if tag not in d:
                continue
            print(
                k,
                tag,
                d[tag]["current"]["n"],
                d[tag]["current"]["support"],
                d[tag]["current"]["correct"],
                d[tag]["before"]["correct"] if k == 5 else "",
                flush=True,
            )
    return dict(methods=name, groups=out, sha256=sha(pred.tobytes()))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage", choices=["record", "check", "score"])
    stage = a.parse_args().stage
    if stage != "score":
        v = derive()
        if stage == "record":
            with PRED.open("xb") as f:
                np.savez_compressed(f, **v)
        existing = np.load(PRED, allow_pickle=False)
        for k, r in v.items():
            assert np.array_equal(r, existing[k])
    d = evaluate(np.load(PRED, allow_pickle=False))
    if stage == "record":
        save(TABLE, d)
    assert d == read(TABLE)
    print(d["methods"], sha(TABLE.read_bytes()))
