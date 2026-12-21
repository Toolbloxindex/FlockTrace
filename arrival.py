"""Cross-correlation evidence at predicted propagation delays. Distances are in millimetres."""

import numpy as np
from scipy import fft, ndimage as ndi, optimize
from split import MICS, RATE, inputs

LEFT, RIGHT = np.triu_indices(5, 1)
T = 24
K = 512
HALF = 112
WINDOW = np.hanning(K).astype("f")
F = fft.rfftfreq(K, 1 / RATE)
BAND = np.logical_and(F >= 375, F <= 9200)
LOW = (F <= 3350) & BAND
LAGS = np.arange(-HALF, HALF + 1)


def norm(x, axis=-1):
    return np.sqrt(np.square(x).sum(axis=axis))


def pose(q, which=0.65):
    # Approximate position of the sound source between beak and head marker.
    return q[..., 0, :] * which + q[..., 1, :] * (1 - which)


def medpose(q):
    return np.median(pose(q), axis=-3)


def propagation(p, par=None):
    if par is None:
        par = (MICS, np.zeros(5))
    loc, offset = par
    d = norm(p[..., None, :] - loc) * (RATE / 343000) + offset
    return d[..., LEFT] - d[..., RIGHT]


def observed(s):
    a = s.audio.astype("f")
    n = a.shape[1]
    # The supplied audio extends ~10 ms beyond the focal call at either end.
    # Every channel has identical time support. Include a short margin for both edges.
    where = np.linspace(98, n - 98, T)
    ix = np.rint(where[:, None] + np.arange(-K // 2, K // 2)).astype(int)
    xy = np.pad(a - a.mean(-1, keepdims=True), ((0, 0), (K // 2, K // 2)))[
        :, ix + K // 2
    ]
    A = fft.rfft(xy * WINDOW, axis=-1).transpose(1, 0, 2)
    mag = np.abs(A)
    # Pair cross spectra normalized to unit modulus in the passband.
    U = A / (mag + 1e-6 * mag.max() + 1e-10)
    P = U[:, LEFT] * U[:, RIGHT].conj()
    p = fft.irfft(P * BAND, axis=-1)[..., LAGS].astype("f")
    lo = fft.irfft(P * LOW, axis=-1)[..., LAGS].astype("f")
    rms = np.sqrt((mag[..., BAND] ** 2).mean(-1))
    level = np.log(rms + 1e-6)
    level -= level.mean()
    return p, lo, level


def profile(data):
    return np.stack([observed(x)[0].mean(0) for x in data])


def read_lag(g, d):
    # g has trailing (pairs,lag), d broadcastable to the first dimensions.
    # Zero-filled or wildly displaced keypoints cannot cause a lookup out of range.
    k = np.clip(d, -HALF + 0.001, HALF - 0.001) + HALF
    i = k.astype(int)
    a = np.take_along_axis(g, i[..., None], axis=-1)[..., 0]
    b = np.take_along_axis(g, (i + 1)[..., None], axis=-1)[..., 0]
    return (a + (b - a) * (k - i)).astype("f")


def simple(data):
    return np.stack([medpose(x.poses) for x in data])


def fit(pos, xc, y):
    # Estimate microphone offsets, jointly constrained by cycles of channel pairs.
    p = pos[np.arange(len(y)), y].astype(float)
    d = propagation(p)
    offsets = np.linspace(-22, 22, 177)
    scores = np.stack([read_lag(xc, d + t).mean(0) for t in offsets])
    top = offsets[scores.argmax(0)]
    D = (np.eye(5)[LEFT] - np.eye(5)[RIGHT])[:, 1:]
    q = np.linalg.lstsq(D, top, rcond=None)[0]
    base = (MICS, np.r_[0, q])
    # Refine equivalent microphone positions and delays, preserving a reference clock.
    # Maximize training-set mean agreement. These are effective paths, not a room survey.
    x = np.c_[np.zeros((5, 3)), base[1]].ravel()
    history = []

    def unpack(x):
        v = x.reshape(5, 4)
        return MICS + v[:, :3] * 14, v[:, 3]

    for sigma in (3.0, 1.4, 0.65):
        a = ndi.gaussian_filter1d(xc.astype(float), sigma, axis=-1)

        def rate(x):
            m, o = unpack(x)
            delta = m[None, :, :] - p[:, None, :]
            s = norm(delta).clip(0.01)
            t = s * RATE / 343000 + o
            k = np.clip(t[:, LEFT] - t[:, RIGHT] + HALF, 1, 2 * HALF - 2)
            ix = k.astype(int)
            f = k - ix
            row = np.arange(len(y))[:, None]
            ci = np.arange(10)[None, :]
            # Cubic Hermite interpolation with a central finite difference at each knot.
            b0, b1, b2, b3 = (a[row, ci, ix + j] for j in (-1, 0, 1, 2))
            u = 0.5 * (b2 - b0)
            v = 0.5 * (b3 - b1)
            w = 3 * (b2 - b1) - 2 * u - v
            z = -2 * (b2 - b1) + u + v
            h = b1 + f * (u + f * (w + f * z))
            dp = u + f * (2 * w + f * 3 * z)
            g = dp @ (np.eye(5)[LEFT] - np.eye(5)[RIGHT])
            grad = (
                np.c_[
                    (delta / s[:, :, None] * g[:, :, None]).sum(0) * 14 * RATE / 343000,
                    g.sum(0),
                ]
                / h.size
            )
            prior = x.copy().reshape(5, 4)
            scale = np.array([0.000008] * 3 + [0.000002])
            loss = -h.mean() + (prior * prior * scale).sum()
            return loss * 1e3, (-grad + 2 * scale * prior).ravel() * 1e3

        lim = [
            (-9, 9) if i % 4 != 3 else ((0, 0) if i == 3 else (-24, 24))
            for i in range(20)
        ]
        res = optimize.minimize(
            rate, x, method="L-BFGS-B", bounds=lim, jac=True, options={"maxiter": 80}
        )
        x = res.x
        history.append(dict(width=sigma, loss=float(res.fun), steps=res.nit))
    return unpack(x), dict(
        initial_pair_peaks=top.tolist(),
        offsets=base[1].tolist(),
        steps=history,
        locations=unpack(x)[0].tolist(),
        delays=unpack(x)[1].tolist(),
    )


def accuracy(values, y):
    return float(np.mean(y == values.argmax(-1)))


def quick_test():
    from split import labels

    train = list(inputs("train"))
    y = labels("train")
    a = simple(train)
    g = profile(train)
    m, diary = fit(a, g, y)
    print(diary)
    for name in ["train", "tune"]:
        if name == "tune":
            train = list(inputs("tune"))
            y = labels("tune")
            a = simple(train)
            g = profile(train)
        for par in [None, (MICS, np.array(diary["offsets"])), m]:
            d = propagation(a, par)
            print(
                name,
                "raw/soft",
                [
                    round(
                        accuracy(
                            read_lag(
                                ndi.gaussian_filter1d(g, k, axis=-1)[:, None], d
                            ).sum(-1),
                            y,
                        ),
                        4,
                    )
                    for k in [0.01, 1.0, 2.0, 3.0, 5.0]
                ],
            )


if __name__ == "__main__":
    quick_test()
