"""Descriptive timing model diagnostics on the old, scored single-call subsets."""

import numpy as np
from studio import load
from arrays import series, fit, values, delays, shift
from broad import wide
from scipy.ndimage import gaussian_filter1d
from scipy.special import logsumexp


def acc(q, y):
    return round(100 * float((np.argmax(q, axis=1) == y).mean()), 2)


def compare(b, test, cal):
    c = b["cc"][test]
    y = b["y"][test]
    p = b["pos"][test]
    print("smooth", [acc(v, y) for v in values(c, p, cal).values()])
    for mode in ["blend", "0", "1"]:
        raw = series(c, mode)
        d = delays(p, cal)
        corr = {}
        for s in [1.4, 2.4, 3.8]:
            sm = gaussian_filter1d(raw, s, axis=-1)
            v = shift(sm, d)[0]
            corr[s] = v
            print(
                mode,
                s,
                acc(v.mean(-1), y),
                "robust",
                acc(np.tanh(10 * v).mean(-1), y),
                "top",
                acc(np.sort(v, axis=-1)[..., 4:].sum(-1), y),
                "nominal",
                [
                    acc(
                        shift(sm, delays(b["markers"][test][:, :, j], cal))[0].mean(-1),
                        y,
                    )
                    for j in [0, 1]
                ],
                flush=True,
            )
        if mode == "blend":
            u = gaussian_filter1d(raw, 1.2, axis=-1)
            rng = np.random.default_rng(90731)
            noise = rng.normal(size=(28, 3))
            noise = np.r_[np.zeros((1, 3)), noise, -noise]
            for factor in [18, 38, 72]:
                v = np.stack(
                    [shift(u, delays(p + x, cal))[0].mean(-1) for x in noise * factor]
                )
                print(
                    "jitter",
                    factor,
                    acc(v.mean(0), y),
                    [
                        acc(logsumexp(beta * v, axis=0), y)
                        for beta in [20, 45, 75, 120, 240]
                    ],
                    flush=True,
                )


def main():
    for k in (2, 5):
        b = load(k)
        early = b["days"] == min(b["days"])
        for func in [fit, wide]:
            cal = func(series(b["cc"][early]), b["pos"][early])
            print(
                k,
                func.__name__,
                np.round(cal["mics"]).astype(int).tolist(),
                np.round(cal["offsets"], 2),
                flush=True,
            )
            compare(b, ~early, cal)


if __name__ == "__main__":
    main()
