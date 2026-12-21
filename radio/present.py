"""Present candidates without identity and keep first-day reference rows in radio order."""

import numpy as np
from antenna import DATE, cached
from lookup import packet, ORDER

FOLDS = {
    "development": {1: DATE[1][1:2]},
    "pilot": {1: DATE[1][2:9]},
    "stress": {1: DATE[1][9:]},
    "confirm": {k: DATE[k][1:] for k in (2, 5)},
}


def compact(d, k, known):
    # This is the only step that has access to the original row order during presentation.
    ix = d["length"].cumsum() - (d["length"] + 1) // 2
    poses = d["pose"][ix]
    z, _ = packet(d, k, known)
    n, m = poses.shape[:2]
    p = poses[:, :, 2]
    if known:
        j = np.broadcast_to(ORDER[k], (n, m))
    else:
        j = np.lexsort(np.moveaxis(p[:, :, ::-1], 2, 0), axis=1)
    pose = np.take_along_axis(poses, j[:, :, None, None], axis=1)
    assert np.array_equal(pose[:, :, 2], z["pos"])
    z["pose"] = pose
    z["radio"] = z["radio"].astype(np.float32)
    return z


def acquire(day, k, known):
    d = cached(day)
    q = compact(d, k, known)
    if not known:
        # Relabel every visual candidate independently before presentation.
        ai = np.random.default_rng(74631).random(q["pos"].shape[:2]).argsort(axis=1)
        alt = np.take_along_axis(
            d["pose"], np.repeat(ai, d["length"], axis=0)[:, :, None, None], axis=1
        )
        z = compact(dict(d, pose=alt), k, False)
        assert all(np.array_equal(z[label], q[label]) for label in q)
    return q


def take(folder, k, day, known, action):
    p = folder / ("day-" + day + ".npz")
    if action != "replay":
        x = acquire(day, k, known)
        if action == "record":
            data = dict(x)
            data["recording"] = data.pop("file")
            with p.open("xb") as handle:
                np.savez_compressed(handle, **data)
    with np.load(p, allow_pickle=False) as g:
        r = dict(g)
    r["file"] = r.pop("recording")
    if action != "replay":
        assert all(np.array_equal(r[label], x[label]) for label in x)
    return r
