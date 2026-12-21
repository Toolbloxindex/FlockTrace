"""Positions in top-camera pixels estimated from calibrated radio measurements alone."""

from snapshots import reference, development, radio, cKDTree
import numpy as np
from scipy.special import logsumexp
from scipy.ndimage import gaussian_filter1d
from lookup import match
import itertools, time


def norm(x):
    return np.sqrt((x * x).sum(axis=-1))


def orient(bank, query, kind="both", take=64, keys=None):
    if keys is None:
        keys = np.arange(len(bank["rf"]))
    memory = radio(bank["rf"][keys], kind)
    features = radio(query, kind)
    ids = np.arange(4)[None, :, None]
    u, v = zip(
        *[
            cKDTree(memory[:, j]).query(features[:, j], k=take, workers=1)
            for j in range(4)
        ]
    )
    distances = np.stack(u, 1)
    idx = keys[np.stack(v, 1)]
    pos = bank["pos"][idx, ids].astype(float)
    assert pos.shape == (len(query), 4, take, 2)
    return distances, idx, pos


def kernel(d, pos, k=12, r=95.0, temp=0.24):
    z = pos[:, :, :k]
    dist = norm(z[:, :, :, None] - z[:, :, None, :])
    logit = -0.5 * (dist / r) ** 2 - (d[:, :, None, :k] - d[:, :, None, :1]) / temp
    score = logsumexp(logit, axis=3)
    pivot = score.argmax(2)
    ii = np.arange(len(z))[:, None]
    jj = np.arange(4)
    w = np.exp(logit[ii, jj, pivot] - score[ii, jj, pivot][:, :, None])
    return np.sum(w[:, :, :, None] * z, axis=2)


def kde(d, pos, x, k=16, r=100.0, temp=0.37):
    err = norm(x[:, None, :, None] - pos[:, :, None, :k])
    return logsumexp(
        -(d[:, :, None, :k] - d[:, :, None, :1]) / temp
        - 2.0 * np.log1p((err / r) ** 2),
        axis=-1,
    )


def free_location(q):
    return {"centroid": q["pos"].mean(0), "median": np.median(q["pos"], 0)}


def evaluate(s, y):
    pre = match(s)[0]
    ok = pre == y
    return [
        int(ok.all(1).sum()),
        round(float(ok.all(1).mean()), 4),
        round(float(ok.mean()), 4),
    ]


def nearest_coupling(f, last):
    return -norm(last[:, :, None] - f[:, None])


def frequency(q, c):
    out = []
    for j in range(4):
        z = q["pos"][:, j]
        d = (
            cKDTree(z)
            .query(c.reshape(-1, 2), k=30, workers=1)[0]
            .reshape(len(c), 4, -1)
        )
        out.append(-np.log(6.0 + d.mean(-1)))
    return np.stack(out, 1)


def benchmark():
    t = time.monotonic()
    a = reference()
    b = development()
    ix = b["center"]
    q = b["rf"][ix]
    loc = b["pos"][ix]
    order = loc[:, :, 0].argsort(1)
    x = np.take_along_axis(loc, order[:, :, None], axis=1)
    y = order.argsort(1)
    n = len(x)
    prior = frequency(a, x)
    print("prior", evaluate(prior, y), time.monotonic() - t)
    for kind in ["both", "power", "phase"]:
        d, idx, pos = orient(a, q, kind, 64)
        print(kind, "neighbors", time.monotonic() - t)
        for k, r, h in [
            (4, 120.0, 0.3),
            (16, 100.0, 0.37),
            (64, 100.0, 0.37),
            (32, 65.0, 0.12),
        ]:
            s = kde(d, pos, x, k=k, r=r, temp=h)
            print(k, r, h, evaluate(s, y), evaluate(s + 0.35 * prior, y))
        for guess in [pos[:, :, 0], kernel(d, pos), np.median(pos[:, :, :5], axis=2)]:
            print(
                "simple",
                evaluate(nearest_coupling(x, guess), y),
                round(float((norm(loc - guess) <= 120).mean()), 4),
            )


if __name__ == "__main__":
    benchmark()
