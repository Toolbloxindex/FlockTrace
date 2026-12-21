"""Generate fixed assignments without evaluating their correspondence to original track order."""

from verify import frozen, score
from antenna import HERE, PROJECT, DATE, sha, read, save
from present import FOLDS, take
from fit import digest
from lookup import part, match, dist, local, KINDS
from rivals import nearest, optics, visual_scores, setup, boosted
import numpy as np
import argparse, time
from pathlib import Path
from threadpoolctl import threadpool_limits

LOC = HERE / "forecasts"
LOCK = HERE / "tracking.lock.json"


def sources():
    files = [
        "radio/" + p
        for p in [
            "TRACKING.md",
            "present.py",
            "rivals.py",
            "forecast.py",
            "judge.py",
            "verify.py",
            "train.lock.json",
            "association.json",
            "models/summary.json",
            "associate.py",
        ]
    ]
    return {f: sha((PROJECT / f).read_bytes()) for f in files}


def offsets(files):
    ix = np.arange(len(files))
    within = ix.copy()
    for f in np.unique(files):
        s = np.flatnonzero(files == f)
        within[s] = np.roll(s, len(s) // 2)
    order = np.argsort(files, kind="stable")
    between = ix.copy()
    between[order] = np.roll(order, len(order) // 2)
    assert np.array_equal(np.sort(within), ix) and np.array_equal(np.sort(between), ix)
    assert not np.any(ix == between)
    return dict(within=within, between=between)


def run_chunk(bank, scene, nets, first, own, controls):
    assigned = {}
    fields = {}

    def add(name, s):
        assert name not in assigned and s.shape == shape and np.isfinite(s).all()
        choices, top = match(s)
        assigned[name] = choices.astype("i1")
        if name == "joint":
            fields["margin"] = np.diff(top, axis=1).ravel()
            fields["logit"] = s.astype("f")

    n, m = scene["pos"].shape[:2]
    shape = (n, m, m)
    for k in KINDS:
        z, q = local(bank, scene, k, full=True)
        s = score(nets[k], z)
        add("joint" if k == "both" else "net_" + k, s)
        if k == "both":
            add("tree_source", boosted(first, z))
            add(
                "tree_local", boosted(own, z) if first is not own else boosted(first, z)
            )
        for name, value in q.items():
            label = k + "_" + name
            if name in ("position", "median", "gap"):
                fields[label] = value.astype("f")
            else:
                add(label, value)
    for name, r in controls.items():
        news = dict(scene, radio=r)
        z, _ = local(bank, news, "both")
        add("roll_" + name, score(nets["both"], z))
    fields["fixed"] = np.broadcast_to(
        np.median(bank["pos"], axis=0), scene["pos"].shape
    ).astype("f")
    a, b = np.triu_indices(m, 1)
    pairs = dist(scene["pos"][:, a] - scene["pos"][:, b])
    fields["separation"] = np.min(pairs, axis=1).astype("f")
    return assigned, fields


def propose(bank, scene, nets, first, own, optic):
    n, m = scene["pos"].shape[:2]
    assert set(bank["file"]).isdisjoint(scene["file"])
    assigned = {}
    fields = {}
    for label, v in (nearest(bank, scene) | visual_scores(optic, scene)).items():
        assigned[label] = match(v)[0].astype("i1")
    controls = offsets(scene["file"])
    saved = [{}, {}]
    for i in range(0, n, 256):
        sl = slice(i, i + 256)
        shifts = {k: scene["radio"][u[sl]] for k, u in controls.items()}
        result = run_chunk(bank, part(scene, sl), nets, first, own, shifts)
        for out, a in zip(saved, result):
            for name, r in a.items():
                out.setdefault(name, []).append(r)
    for dest, r in zip((assigned, fields), saved):
        for k, v in r.items():
            dest[k] = np.concatenate(v)
    order = sorted(assigned)
    fields["method"] = np.array(order)
    fields["assignment"] = np.stack([assigned[k] for k in order], axis=1)
    assert (np.sort(fields["assignment"], axis=-1) == np.arange(m)).all()
    assert all(v.shape[0] == n for k, v in fields.items() if k != "method")
    assert all(np.isfinite(v).all() for k, v in fields.items() if k != "method")
    return fields


def verify_saved(p, computed, mode):
    if mode == "record":
        with p.open("xb") as handle:
            np.savez_compressed(handle, **computed)
    with np.load(p, allow_pickle=False) as t:
        assert set(t.files) == set(computed)
        for name, value in computed.items():
            if value.dtype.kind == "f":
                assert np.allclose(t[name], value, rtol=2e-6, atol=0.00002), name
            else:
                assert np.array_equal(t[name], value), (
                    name,
                    int((t[name] != value).sum()),
                )


def locked(fold):
    return fold != "development"


def forecast(fold, mode, folder):
    start = time.monotonic()
    folder.mkdir(exist_ok=True, parents=True)
    if locked(fold):
        assert read(LOCK) == sources()
        plan = HERE / ("transfer.lock.json" if fold == "confirm" else "track.lock.json")
        assert sha(LOCK.read_bytes()) in read(plan)["snapshot"]["command"]
    models = frozen()
    calibration = (
        "record"
        if mode == "record" and fold in ("development", "pilot")
        else mode
        if mode != "record"
        else "replay"
    )
    a = take(folder, 1, DATE[1][0], True, calibration)
    assert digest(a) == read(HERE / "train.lock.json")["input"]
    initial = setup(a)
    for k, days in FOLDS[fold].items():
        bank = a if k == 1 else take(folder, k, DATE[k][0], True, mode)
        own = initial if k == 1 else setup(bank)
        visual = optics(bank)
        for d in days:
            q = take(folder, k, d, False, mode)
            pred = propose(bank, q, models, initial, own, visual)
            p = folder / ("guess-" + d + ".npz")
            verify_saved(p, pred, mode)
            print(
                d,
                pred["assignment"].shape,
                sha(p.read_bytes()),
                round(time.monotonic() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("action", choices=["freeze", "record", "replay", "check"])
    a.add_argument("part", choices=sorted(FOLDS), nargs="?", default="pilot")
    a.add_argument("--folder", type=Path, default=LOC)
    opt = a.parse_args()
    with threadpool_limits(1):
        if opt.action == "freeze":
            frozen()
            save(LOCK, sources())
            print(sha(LOCK.read_bytes()))
        else:
            forecast(opt.part, opt.action, opt.folder)
