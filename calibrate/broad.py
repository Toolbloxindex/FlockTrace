"""Array fitting from unordered possible source locations. No caller identities are accepted."""

import sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi, optimize
from scipy.special import softmax, logsumexp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
from measure import LEFT, RIGHT, MIC, R, HZ

M = np.eye(5)[LEFT] - np.eye(5)[RIGHT]
V = HZ / 343000
K = np.arange(10)[None, None, :]


def reference():
    return dict(mics=MIC.tolist(), offsets=np.zeros(5).tolist())


def delays(x, cal):
    m = np.asarray(cal["mics"])
    b = np.asarray(cal["offsets"])
    t = np.linalg.norm(x[..., None, :] - m, axis=-1) * V + b
    return t[..., LEFT] - t[..., RIGHT]


def series(cc, mode="blend"):
    # Equal weight per channel pair. Slight floor damps almost-silent correlations.
    q = cc / (0.010 + abs(cc).max(axis=-1, keepdims=True))
    if mode == "blend":
        return 0.48 * q[:, 0] + 0.52 * q[:, 1]
    return q[:, int(mode)]


def shift(v, q):
    # v by observation, pair and lag. q by observation, candidate and pair.
    u = np.clip(q + R, 1, 2 * R - 1.00001)
    i = u.astype(int)
    s = u - i
    b = np.arange(len(v))[:, None, None]
    x, y, z, t = (v[b, K, i + j] for j in (-1, 0, 1, 2))
    a = 0.5 * (z - x)
    h = 0.5 * (t - y)
    l = 3 * (z - y) - 2 * a - h
    p = -2 * (z - y) + a + h
    return y + s * (a + s * (l + s * p)), a + s * (2 * l + 3 * p * s)


def initialize(pos, xc):
    d = np.rint(delays(pos, reference())).astype(int) + R
    delta = np.arange(-22, 23)
    values = np.zeros((10, len(delta)))
    q = ndi.gaussian_filter1d(xc.astype("d"), 0.95, axis=-1)
    for i in range(0, len(pos), 128):
        m = d[i : i + 128]
        ix = m[..., None] + delta
        assert ix.min() >= 0 and ix.max() <= 2 * R
        a = q[np.arange(i, i + len(m))[:, None, None, None], K[..., None], ix]
        values += a.mean(1).sum(0)
    peaks = delta[np.argmax(values, axis=1)]
    init = np.linalg.lstsq(M[:, 1:], peaks, rcond=None)[0]
    return np.r_[0.0, init], peaks


def wide(xc, pos, rigid=False, uniform=False, start=None):
    assert xc.shape == (len(pos), 10, 2 * R + 1)
    pts = pos.astype(float)
    if start is None:
        off, peaks = initialize(pts, xc)
        w = np.zeros((5, 4))
        w[:, 3] = off
    else:
        off = start["offsets"]
        peaks = []
        w = np.c_[(np.array(start["mics"]) - MIC) / 14, off]
    limits = [
        (-19, 19)
        if j % 4 != 3 and not rigid
        else ((-24, 24) if j % 4 == 3 and j != 3 else (0.0, 0.0))
        for j in range(20)
    ]

    def config(w):
        a = w.reshape(5, 4)
        return MIC + 14 * a[:, :3], a[:, 3]

    scale = np.array([0.000016] * 3 + [0.000004])
    trace = []
    for sigma, tau in [(3.2, 38), (1.6, 58), (0.95, 48)]:
        smooth = ndi.gaussian_filter1d(xc.astype("d"), sigma, axis=-1)

        def value(w):
            m, offset = config(w)
            delta = m - pts[:, :, None, :]
            distance = np.sqrt(np.square(delta).sum(-1)).clip(min=0.1)
            t = distance * V + offset
            g, deriv = shift(smooth, t[:, :, LEFT] - t[:, :, RIGHT])
            s = g.mean(-1)
            if uniform:
                weight = np.full(s.shape, 1.0 / s.shape[1])
                reward = s.mean()
            else:
                weight = softmax(s * tau, axis=1)
                reward = logsumexp(s * tau, axis=1).mean() / tau
            gradient = (deriv @ M) * weight[..., None]
            raw = np.c_[
                (gradient[..., None] * delta / distance[..., None]).sum((0, 1))
                * 14
                * V,
                gradient.sum((0, 1)),
            ] / (len(s) * 10.0)
            penalty = w.reshape(5, 4)
            loss = (scale * (penalty**2)).sum() - reward
            return loss * 1000, (2 * scale * penalty - raw).ravel() * 1000

        r = optimize.minimize(
            value,
            w.ravel(),
            method="L-BFGS-B",
            jac=True,
            bounds=limits,
            options={"maxiter": 65, "ftol": 1.0e-9},
        )
        assert np.isfinite(r.fun) and np.isfinite(r.x).all()
        w = r.x
        trace.append([sigma, r.nit, round(float(r.fun), 7)])
    m, offset = config(w)
    return dict(
        mics=m.tolist(),
        offsets=offset.tolist(),
        pair_init=list(map(int, peaks)),
        trace=trace,
    )


def values(cc, pos, cal):
    a = series(cc)
    x = delays(pos, cal)
    v = a[
        np.arange(len(pos))[:, None, None, None],
        K[..., None],
        np.clip(np.rint(x).astype(int)[..., None] + R + np.arange(-5, 6), 0, 2 * R),
    ]
    scores = {"center": shift(a, x)[0].mean(-1)}
    for w in [1, 2, 3, 5]:
        scores["peak" + str(w)] = v[..., 5 - w : 6 + w].max(-1).mean(-1)
    for sigma in [1.0, 2.0, 3.0]:
        u = ndi.gaussian_filter1d(a, sigma, axis=-1)
        scores["smooth" + str(int(sigma))] = shift(u, x)[0].mean(-1)
    return scores
