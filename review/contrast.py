"""Recompute BP01 decisions and pressure-test the unit of analysis."""

import sys
import math
from collections import Counter
import numpy as np
from panel import Path, read, stream, inspect, save, DAYS

RIVALS = "frequency phat soft latency fitted pose tree matched".split()
METHODS = [
    "model",
    *RIVALS,
    "tile",
    "without",
    "spectral",
    "direct",
    "shuffle",
    "reversed",
]


def clusters(q, mode):
    if mode == "row":
        return np.arange(len(q))
    if mode == "stem":
        return np.unique([r["stem"] for r in q], return_inverse=True)[1]
    if mode == "date":
        return np.array([r["day"] - 7 for r in q])
    # Connected windows on the same timeline. The crop includes +/-10 ms.
    spans = []
    for i, r in enumerate(q):
        if mode == "crop":
            a, b = r["lo"] - 0.01, r["hi"] + 0.01
        else:
            a = min(x for c, x, y in r["calls"])
            b = max(y for c, x, y in r["calls"]) + float(mode)
        spans.append((r["stem"], a, b, i))
    out = np.zeros(len(q), int)
    last, end, j = None, 0, -1
    for s, a, b, i in sorted(spans):
        if s != last or a >= end:
            j += 1
            last, end = s, b
        end = max(b, end)
        out[i] = j
    return out


def margins(matrix):
    return matrix[..., 0] - matrix[..., 1:9].max(axis=-1)


def ci(x):
    return np.percentile(x, [2.5, 97.5])


def group_stats(hits, ix, registered=False):
    sizes = np.bincount(ix)
    m = len(sizes)
    assert min(sizes) > 0
    sums = np.stack([np.bincount(ix, weights=col) for col in hits.T], axis=1)
    eq = (sums / sizes[:, None]).mean(axis=0)
    loo = (sums.sum(axis=0) - sums) / (sizes.sum() - sizes[:, None])
    gap = margins(loo)
    rng = np.random.default_rng(556017 if registered else 754450)
    prob = np.full(m, 1 / m)
    samples = []
    for _ in range(20):
        if registered:
            weights = rng.multinomial(m, prob, size=1000)
        else:
            weights = np.array(
                [np.bincount(v, minlength=m) for v in rng.integers(m, size=(1000, m))]
            )
        values = (weights @ sums) / (weights @ sizes)[:, None]
        equal_draw = weights @ (sums / sizes[:, None]) / m
        samples.append(
            np.stack(
                [
                    values[:, 0],
                    margins(values),
                    values[:, 9] - values[:, 10],
                    margins(equal_draw),
                ],
                axis=1,
            )
        )
    v = np.concatenate(samples)
    diff = sums[:, 0] - sums[:, 8]
    wins = int((diff > 0).sum())
    n = int(np.count_nonzero(diff))
    sign = sum(math.comb(n, k) for k in range(wins, n + 1)) / 2**n
    return dict(
        n=m,
        largest=int(sizes.max()),
        singletons=int(sum(sizes == 1)),
        effective_equal_variance=1 / np.sum((sizes / sizes.sum()) ** 2),
        equal_accuracy=eq[0],
        equal_margin=margins(eq),
        equal_margin_ci=ci(v[:, 3]),
        equal_best=METHODS[1 + np.argmax(eq[1:9])],
        fixed_matched_w_t_l=[wins, m - n, n - wins],
        sign_one=sign,
        loo=[gap.min(), gap.max()],
        accuracy_ci=ci(v[:, 0]),
        margin_ci=ci(v[:, 1]),
        ablation_ci=ci(v[:, 2]),
    )


def paired(hits):
    rates = hits.mean(axis=0)
    rival = METHODS[1 + np.argmax(rates[1:9])]
    a, b = hits[:, 0], hits[:, 8]
    return dict(
        n=len(hits),
        model=a.mean(),
        matched=b.mean(),
        strongest=rival,
        delta=margins(rates),
        both=int(sum(a * b)),
        model_only=int(sum(a * (1 - b))),
        matched_only=int(sum((1 - a) * b)),
        neither=int(sum((1 - a) * (1 - b))),
        spectral=rates[11],
        shuffle=rates[13],
        reversed=rates[14],
    )


def reconcile(root, q):
    rec = read(root / "pilot/scores.json")
    pred = read(root / "pilot/predictions.json")
    tab = {k: np.asarray(z) for k, z in pred["scores"].items()}
    assert all(v.shape == (len(q), 4) and np.isfinite(v).all() for v in tab.values())
    arrive = sum(tab[k] for k in ["direct", "replica", "first"]) / 3
    spectrum = sum(tab[k] for k in ["west", "east", "tile"]) / 3
    for key, v in [
        ("arrival", arrive),
        ("spectral", spectrum),
        ("model", (arrive + 2 * spectrum) / 3),
    ]:
        assert np.max(abs(v - tab[key])) < 2e-6
        assert np.array_equal(v.argmax(axis=1), tab[key].argmax(axis=1))
    y = np.array([r["slot"] for r in q])
    picks = {k: v.argmax(axis=1) for k, v in tab.items()}
    for k, j in picks.items():
        assert abs(rec["accuracy"][k] - (j == y).mean()) < 1.0e-12
    hits = np.stack([picks[k] == y for k in METHODS], axis=1).astype(float)
    stem = clusters(q, "stem")
    for i, (r, t) in enumerate(zip(q, rec["rows"], strict=True)):
        assert t["file"] == stem[i] and t["row"] == i and t["day"] == r["date"]
        assert t["y"] == r["slot"] and t["choice"] == picks["model"][i]
        assert abs(t["seconds"] - (r["hi"] - r["lo"])) < 1e-8
        assert t["other_seconds"] == (None if r["longest"] == -99 else r["longest"])
    return rec, hits, picks, y


def solve(root):
    data = list(stream(root))
    inspect(data)
    q = [r for r in data if r["part"] == 2]
    rec, h, p, y = reconcile(root, q)
    assert np.all(
        p["frequency"]
        == np.bincount([r["slot"] for r in data if not r["part"]]).argmax()
    )
    parts = {
        name: clusters(q, name)
        for name in ["row", "crop", "0", "1", "5", "stem", "date"]
    }
    report = {k: group_stats(h, g) for k, g in parts.items()}
    locked = group_stats(h, parts["stem"], True)
    for k, field in [
        ("loo", "leave_one_recording"),
        ("accuracy_ci", "top1_95"),
        ("margin_ci", "paired_95"),
        ("ablation_ci", "tile_minus_without_95"),
    ]:
        assert np.allclose(locked[k], rec[field], rtol=0, atol=1.0e-12)
    dates = {DAYS[d + 7]: paired(h[parts["date"] == d]) for d in range(3)}
    birds = {str(k): paired(h[y == k]) for k in range(4)}
    equal = np.array([h[y == k].mean(axis=0) for k in range(4)]).mean(axis=0)
    pilot = paired(h)
    assert sum(r["delta"] > 0 for r in dates.values()) == rec["days_won"] == 2
    assert (
        min(
            pilot["model"] - 0.60,
            pilot["delta"] - 0.05,
            pilot["model"] - pilot["shuffle"] - 0.08,
        )
        > 0
    )
    assert locked["margin_ci"][0] > 0 and locked["n"] >= 20 and len(q) >= 160
    both = []
    for i, r in enumerate(q):
        for j, t in enumerate(q[:i]):
            if r["stem"] == t["stem"] and min(r["hi"], t["hi"]) > max(r["lo"], t["lo"]):
                assert r["slot"] != t["slot"]
                both.append((i, j))
    ix = np.asarray(both)
    both_stats = {
        k: dict(
            both_correct=int(np.sum((p[k][ix] == y[ix]).all(1))),
            same_choice=int(np.sum(p[k][ix[:, 0]] == p[k][ix[:, 1]])),
        )
        for k in ["model", "matched", "spectral"]
    }
    longest = np.array([r["longest"] for r in q])
    frac = np.array([r["fraction"] for r in q])
    near = lambda r: any(
        c != r["slot"] and max(abs(r["lo"] - a), abs(r["hi"] - b)) < 0.020
        for c, a, b in r["calls"]
    )
    ms = lambda t: int(round(1000 * t))
    rounded = [
        max(
            [
                min(ms(r["hi"]), ms(b)) - max(ms(r["lo"]), ms(a))
                for c, a, b in r["calls"]
                if c != r["slot"]
            ],
            default=-999,
        )
        for r in q
    ]
    slices = dict(
        no_overlap=longest <= 0,
        positive=longest > 0,
        at_least_20ms=longest >= 0.02,
        rounded_positive=np.asarray(rounded) > 0,
        rounded_20ms=np.asarray(rounded) >= 20,
        restricted=[r["restricted"] > 0 for r in q],
        covered_half=frac >= 0.5,
        covered_all=frac >= 1 - 1.0e-6,
        near_both=[near(r) for r in q],
        paired_scored=np.isin(np.arange(len(q)), ix),
        minor_three=y != 3,
        agreeing_lists=[not r["set_diff"] for r in q],
    )
    subsets = {}
    for k, rows in slices.items():
        if np.sum(rows):
            subsets[k] = paired(h[rows])
            if np.sum(rows) >= 60:
                s = np.unique(parts["stem"][rows], return_inverse=True)[1]
                subsets[k]["paired_ci"] = group_stats(h[rows], s)["margin_ci"]
    errors = {}
    for k in ["model", "matched"]:
        inactive = other = 0
        for i, r in enumerate(q):
            if p[k][i] != y[i]:
                if any(
                    c == p[k][i] and min(r["hi"], b) > max(r["lo"], a)
                    for c, a, b in r["calls"]
                ):
                    other += 1
                else:
                    inactive += 1
        errors[k] = dict(active_rival=other, no_active_interval=inactive)
    return dict(
        primary=pilot,
        locked_boot=locked,
        alternative_groups=report,
        birds=birds,
        dates=dates,
        macro_model=equal[0],
        macro_margin=margins(equal),
        omit_bird={str(k): paired(h[y != k]) for k in range(4)},
        subsets=subsets,
        pairs=dict(n=len(ix), distinct_rows=len(np.unique(ix)), **both_stats),
        errors=errors,
    )


if __name__ == "__main__":
    v = solve(Path(sys.argv[1]))
    save("contrast.json", v)
    print(v["primary"], v["locked_boot"], v["pairs"])
