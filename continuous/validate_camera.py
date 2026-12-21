"""Blind forecasts and separate scoring of the optical instrument."""

import argparse, sys
import numpy as np
from pathlib import Path
from camera import STORE, PROJECT, HERE, points, rows, sha, read, save
from reader import forecast, separation, WEIGHTS
from landmark import gaps, describe
from train_camera import sources

LOCK = HERE / "detector.lock.json"


def freeze():
    src = sources()
    for f in [
        "continuous/reader.py",
        "continuous/validate_camera.py",
        "continuous/learn.images.json",
        "continuous/tune.images.json",
        "continuous/camera-pilot.lock.json",
        "continuous/detector/training.json",
    ]:
        src[f] = sha((PROJECT / f).read_bytes())
    return src


def clear(d):
    return (
        (d["cpeak"] > 0.0).all(1)
        & (d["secondary"] >= 0.5).all(1)
        & (d["viewgap"] <= 24).all(1)
        & (separation(d["color"]) >= 60)
    )


def compare(d, gt, days, prior):
    n = len(gt)
    ok = clear(d)
    x = d["color"]
    order = np.arange(n)
    for day in np.unique(days):
        i = np.flatnonzero(days == day)
        order[i] = np.roll(i, len(i) // 2)
    methods = {k: d[k] for k in ("color", "gray", "shade")}
    methods.update(rolled=x[order], static=np.broadcast_to(prior, x.shape))
    result = {}
    for key, v in methods.items():
        err = gaps(gt, v, key == "gray")
        result[key] = dict(
            overall=describe(err),
            clear=describe(err[ok]) if ok.any() else None,
            dates={
                day: describe(err[days == day]) for day in sorted(set(days.tolist()))
            },
        )
    got = result["color"]["overall"]
    hits = got["per_frame"]
    checks = dict(
        overall=hits >= 0.80 * n,
        each=got["correct"] >= 0.92 * got["n"],
        coverage=bool(ok.mean() >= 0.40),
        clear=bool(
            ok.any() and result["color"]["clear"]["per_frame"] >= 0.96 * int(ok.sum())
        ),
        gain=hits - max(result[k]["overall"]["per_frame"] for k in ("rolled", "shade"))
        >= 0.10 * n,
    )
    return dict(
        results=result,
        n=n,
        clear=int(ok.sum()),
        gates=checks,
        valid=all(checks.values()),
    )


def run(action, part, device, out):
    if action == "freeze":
        save(LOCK, freeze())
        print(sha(LOCK.read_bytes()))
        return
    if part == "held":
        assert read(LOCK) == freeze()
        assert (
            sha(LOCK.read_bytes())
            in read(HERE / "camera-confirm.lock.json")["snapshot"]["command"]
        )
    out.mkdir(exist_ok=True, parents=True)
    path = out / (part + ".pred.npz")
    gtpath = out / (part + ".truth.npz")
    dest = out / (part + ".json")
    if action in ("record", "check"):
        fresh = forecast(part, device=device)
        if action == "record":
            with path.open("xb") as g:
                np.savez_compressed(g, **fresh)
        with np.load(path, allow_pickle=False) as data:
            for k, v in fresh.items():
                assert np.allclose(v, data[k], atol=0.002, rtol=1.0e-6), k
            assert np.array_equal(clear(fresh), clear(data))
        print(
            "predictions",
            len(fresh["color"]),
            int(sum(clear(fresh))),
            sha(path.read_bytes()),
        )
        if action == "record":
            return
    if action in ("open", "check"):
        z = points(part)
        prior = np.median(points("learn")[:, :, 2], axis=0)
        if action == "open":
            with gtpath.open("xb") as g:
                np.savez_compressed(g, landmark=z, prior=prior)
        with np.load(gtpath, allow_pickle=False) as v:
            assert np.array_equal(z, v["landmark"]) and np.array_equal(
                prior, v["prior"]
            )
    info = rows(part)
    with (
        np.load(gtpath, allow_pickle=False) as gt,
        np.load(path, allow_pickle=False) as d,
    ):
        r = compare(d, gt["landmark"], np.array([v["day"] for v in info]), gt["prior"])
    r.update(
        sources=len({v["stem"] for v in info}),
        forecast=sha(path.read_bytes()),
        reference=sha(gtpath.read_bytes()),
        input=sha((HERE / (part + ".images.json")).read_bytes()),
    )
    if action == "open":
        save(dest, r)
    assert r == read(dest)
    print(r["gates"], r["valid"], r["n"], r["clear"])
    for k, m in r["results"].items():
        print(k, m["overall"], m["clear"])


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("action", choices=["freeze", "record", "open", "score", "check"])
    a.add_argument("part", choices=["tune", "held"], nargs="?", default="tune")
    a.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a.add_argument("--out", type=Path, default=HERE / "visual")
    opt = a.parse_args()
    run(opt.action, opt.part, opt.device, opt.out)
