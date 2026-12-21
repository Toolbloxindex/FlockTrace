"""Sample the measured correlation field on every candidate trajectory.

No order-dependent features are used. Only poses and five simultaneous
microphone waveforms enter encode(). No date, call identity or telemetry.
"""

import numpy as np
from scipy import ndimage as ndi
from arrival import medpose, pose, norm, propagation, T, HALF, observed
from split import MICS

L = np.arange(-7, 8)


def parameters(cal):
    return np.array(cal["locations"]), np.array(cal["delays"])


def track(positions):
    ix = np.linspace(0, len(positions) - 1, T)
    lo = np.minimum(np.floor(ix).astype(int), len(positions) - 2)
    f = (ix - lo)[:, None, None]
    return positions[lo] * (1 - f) + positions[lo + 1] * f


def patches(g, offset):
    # g time,pair,lag. offset candidate,time,pair
    values = (offset[..., None] + L + HALF).clip(0, 2 * HALF - 0.01)
    ix = values.astype("i")
    k = values - ix
    c = np.arange(10)[None, None, :, None]
    t = np.arange(T)[None, :, None, None]
    r = g[t, c, ix]
    return (r + (g[t, c, ix + 1] - r) * k).astype("f")


def sample_mean(g, d, sigma=0):
    if sigma:
        g = ndi.gaussian_filter1d(g, sigma, axis=-1)
    return np.asarray(patches(g, d)[..., 7].mean((1, 2)))


def motion(x):
    mid = medpose(x)
    axis = (x[:, :, 0] - x[:, :, 1]).mean(0)
    ax = axis / norm(axis).clip(1)[:, None]
    steps = norm(np.diff(x, axis=0))
    rel = norm(x[:, :, 0] - x[:, :, 1])
    dist = norm(mid[:, None] - MICS).clip(8)
    direction = ((MICS - mid[:, None]) * ax[:, None, :]).sum(-1) / dist
    v = (mid - [600, -1250, 520]) / 300
    return np.c_[
        v,
        ax,
        np.log(dist / 500),
        direction,
        np.log1p(steps.mean(0)),
        np.log1p(steps.max(0)),
        rel.mean(0) / 20,
        rel.std(0) / 5,
    ]


def encode(s, cal, custom=None):
    p, lo, level = observed(s)
    b = s.poses if custom is None else custom
    geo = motion(b).astype("f")
    pos = pose(b)
    # Downweight tracker jitter. Interpolate time within this short call.
    path = (0.6 * np.median(pos, 0, keepdims=True) + 0.4 * track(pos)).transpose(
        1, 0, 2
    )
    par = parameters(cal)
    d = propagation(path, par)
    d0 = propagation(path)
    dg = propagation(path, (MICS, np.array(cal["offsets"])))
    raw = np.stack(
        [
            sample_mean(p, d0),
            sample_mean(p, d0, 3),
            sample_mean(p, dg, 3),
            sample_mean(p, d, 3),
        ],
        -1,
    )
    # Learned input for a candidate is a pair of local time by delay fields
    # plus aligned amplitude ratios and the motion features.
    broad = patches(p, d)
    bass = patches(lo, d)
    both = np.stack([broad, bass], 2)
    logd = np.log(norm(path[:, :, None, :] - par[0]).clip(10))
    err = level[None, :, :] + logd
    err = err - err.mean(-1, keepdims=True)
    mods = norm(np.diff(path, axis=1, prepend=path[:, :1])).clip(0, 35)
    u = (path - np.median(path, axis=1, keepdims=True)).clip(-50, 50)
    chan = np.concatenate(
        [
            err,
            np.broadcast_to(level, err.shape),
            logd - logd.mean(-1, keepdims=True),
            d / 35,
            u / 10,
            mods[..., None] / 5,
        ],
        -1,
    )
    q = np.exp(-0.5 * (L[:, None] / np.array([0.85, 2.4, 4.0])) ** 2)
    q = q / q.sum(0)
    hs = both @ q
    a = hs.mean(3)
    # The tabular rival sees per-pair strengths, temporal features and confidence.
    z = [
        geo,
        raw,
        err.mean(1),
        err.std(1),
        np.abs(err).mean((1, 2))[:, None],
        np.abs(err).mean(2).min(1)[:, None],
    ]
    for v in [
        hs.mean(1),
        hs.std(1)[:, :, :, 1],
        a.mean(1),
        a.std(1),
        a.max(1),
        a.min(1),
        a[:, 3:-3].mean(1),
        a[:, :5].mean(1),
        a[:, -5:].mean(1),
        a[:, 6:-6].mean(1),
        both.mean(1).max(-1),
    ]:
        z.append(v.reshape(len(d), -1))
    centered = a - a.mean(0, keepdims=True)
    quality = both[:, 3:-3].mean((1, 3))
    z.extend(
        [
            centered.max(1).reshape(len(d), -1),
            quality.reshape(len(d), -1),
            np.std(a[:, :, 0, 1], 1)[:, None],
        ]
    )
    features = np.concatenate(z, 1)
    return tuple(np.nan_to_num(r.astype("f")) for r in (both, chan, geo, raw, features))


def transform(data, cal):
    return dict(
        zip(
            ("fields", "chan", "geo", "raw", "features"),
            (np.stack(x) for x in zip(*(encode(s, cal) for s in data))),
        )
    )


def select(x, ix):
    return {k: v[ix] for k, v in x.items()}


def calibrate(data, y):
    from arrival import fit, simple, profile

    _, cal = fit(simple(data), profile(data), y)
    return cal


def derive_cache(split, cal=None):
    from split import inputs, labels
    from source import CACHE, save
    import time

    start = time.perf_counter()
    a = list(inputs(split))
    if cal is None:
        assert split == "train"
        cal = calibrate(a, labels(split))
        save(CACHE / "calibration.json", cal)
    x = transform(a, cal)
    np.savez(CACHE / f"{split}-features.npz", **x)
    print(
        split,
        len(a),
        round(time.perf_counter() - start, 3),
        [(key, z.shape, round(float(z.std()), 3)) for key, z in x.items()],
    )
    return cal


if __name__ == "__main__":
    cal = derive_cache("train")
    derive_cache("tune", cal)
