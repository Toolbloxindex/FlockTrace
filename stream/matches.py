"""One-to-one matches of a fixed proposal budget with independent observed times and positions."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from field import HZ, STEP, K


def count(ok):
    a, b = linear_sum_assignment(~ok)
    return int(ok[a, b].sum())


def rate(seq, clock, truth, restrict=K):
    t = np.asarray(truth)
    x = np.asarray(seq[:restrict]).astype(float)
    seconds = x[:, 0] * STEP / HZ - clock
    timed = (seconds[:, None] >= t[:, 0] - 0.020) & (
        seconds[:, None] <= t[:, 1] + 0.020
    )
    delta = np.linalg.norm(x[:, None, 1:] - t[None, :, 2:], axis=-1)
    overall = (delta <= 150) & timed
    return dict(
        n=len(t),
        time=count(timed),
        joint=count(overall),
        fine=count((delta <= 75) & timed),
        core=count(
            (delta <= 150)
            & (seconds[:, None] >= t[:, 0])
            & (seconds[:, None] <= t[:, 1])
        ),
    )


def collect(rows):
    a = {}
    for fcst, clock, truth in rows:
        for k, r in fcst.items():
            n = rate(r, clock, truth)
            v = a.setdefault(k, {m: 0 for m in n})
            for m in n:
                v[m] += n[m]
    return a


def show(a):
    for k, v in sorted(a.items(), key=lambda x: -x[1]["joint"]):
        print(
            k,
            *(v[i] for i in ("joint", "fine", "core", "time", "n")),
            round(v["joint"] / v["n"], 4),
        )
