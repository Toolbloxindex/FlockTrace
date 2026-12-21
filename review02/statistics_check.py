"""Independent event and recording-level transfer statistics."""

import sys
import itertools
from math import comb
import numpy as np
from inputs import Path, records, read, save, SIZES


def pct(x):
    return np.percentile(x, [2.5, 97.5])


def paired(z, keys, which=0):
    # Rows are observations, column 0 is the scorer, others are rivals.
    flags = z.mean(axis=0)
    idx = 1 + int(flags[1:].argmax())
    a, b = z[:, 0], z[:, idx]
    return dict(
        n=len(z),
        right=int(sum(a)),
        model=flags[0],
        best=keys[idx],
        rival_right=int(sum(b)),
        rival=flags[idx],
        gap=flags[0] - flags[idx],
        model_alone=int(sum((a == 1) & (b == 0))),
        rival_alone=int(sum((a == 0) & (b == 1))),
        both=int(sum(a * b)),
        neither=int(sum((1 - a) * (1 - b))),
    )


def gap(m):
    return m[:, 0] - m[:, 1:].max(axis=1)


def boots(z, ix, keys, replicate=False):
    keys_ix, rank = np.unique(ix, return_inverse=True)
    m = len(keys_ix)
    sizes = np.bincount(rank)
    counts = np.zeros((m, z.shape[1]))
    np.add.at(counts, rank, z)
    by = counts / sizes[:, None]
    if replicate:
        draws = np.random.default_rng(313779).multinomial(
            m, np.full(m, 1 / m), size=20000
        )
    else:
        samples = np.random.default_rng(827327).integers(m, size=(20000, m))
        draws = np.array([np.bincount(j, minlength=m) for j in samples])
    w = (draws @ counts) / (draws @ sizes)[:, None]
    e = draws @ by / m
    loo = (counts.sum(axis=0) - counts) / (len(z) - sizes[:, None])
    v = by.mean(axis=0)
    k = 1 + np.argmax(v[1:])
    d = by[:, 0] - by[:, k]
    return dict(
        n=m,
        accuracy_ci=pct(w[:, 0]),
        gap_ci=pct(gap(w)),
        largest=int(max(sizes)),
        equivalent_count=float(1 / np.sum((sizes / len(z)) ** 2)),
        singletons=int(sum(sizes == 1)),
        drop=[gap(loo).min(), gap(loo).max()],
        equal_accuracy=v[0],
        equal_best=keys[k],
        equal_gap=v[0] - v[k],
        equal_ci=pct(gap(e)),
        wtl=[int(sum(d > 0)), int(sum(d == 0)), int(sum(d < 0))],
    )


def solve(root, part):
    q, identity, _ = records(root, part)
    src = read(root / "transfer/predictions.json")[part]["scores"]
    n = SIZES[part]
    assert all(
        np.asarray(v).shape == (len(q), n) and np.isfinite(v).all()
        for v in src.values()
    )
    preds = {k: np.asarray(v).argmax(axis=1) for k, v in src.items()}
    y = np.array([r["slot"] for r in q])
    dates = np.array([r["date"] for r in q])
    stems = np.array([r["video_stem"] for r in q])
    p = preds["model"]
    freq = ["frequency"] + ["constant%d" % j for j in range(1, n)]
    assert all(np.all(preds[k] == j) for j, k in enumerate(freq))
    keys = ["model", *freq, *"phat soft latency fitted pose tree matched".split()]
    hits = lambda y: np.stack([preds[k] == y for k in keys], axis=1).astype(float)
    z = hits(y)
    overlap = np.array([r["overlap"] for r in q])
    rows = dict(
        positive=overlap > 0,
        at_least_20ms=overlap >= 0.02,
        nested=np.array([r["nested"] for r in q]),
        strict=np.array([r["strict"] for r in q]),
        nonpositive=overlap <= 0,
        consistent=np.array([not r["short_diff"] for r in q]),
    )
    # Quantify ambiguous starts and ends, and repeated use of the same competing call.
    close = lambda r: any(
        max(abs(a - r["a"]), abs(b - r["b"])) < 0.02 for _, _, a, b in r["others"]
    )
    rows["close_ends"] = np.array([close(r) for r in q])
    intervals = set()
    pairs = []
    for stem in np.unique(stems):
        ix = np.flatnonzero(stems == stem)
        for i, j in itertools.combinations(ix, 2):
            r, t = q[i], q[j]
            if y[i] != y[j] and min(r["b"], t["b"]) > max(r["a"], t["a"]):
                pairs.append((i, j))
        for i in ix:
            r = q[i]
            intervals.update(
                (stem, c, a, b)
                for c, _, a, b in r["others"]
                if min(r["b"], b) > max(r["a"], a)
            )
    out = dict(
        primary=paired(z, keys),
        days={},
        slots={},
        subsets={},
        joint={},
        competing_events=len(intervals),
        active_rival_errors={},
        frequencies={k: int(sum(j == y)) for k, j in preds.items()},
    )
    for k, j in preds.items():
        out["active_rival_errors"][k] = sum(
            any(
                c == j[i] and min(r["b"], b) > max(r["a"], a)
                for c, _, a, b in r["others"]
            )
            for i, r in enumerate(q)
        )
    for label, groups in [("slots", y), ("days", dates)]:
        for i in np.unique(groups):
            sub = groups == i
            out[label][str(i)] = dict(
                result=paired(z[sub], keys), without=paired(z[~sub], keys)
            )
    out["macro"] = float(np.mean([v["result"]["model"] for v in out["slots"].values()]))
    out["wins"] = sum(v["result"]["gap"] > 0 for v in out["days"].values())
    if pairs:
        i, j = np.array(pairs).T
        rows["paired_targets"] = np.isin(np.arange(len(y)), np.unique(pairs))
        two = z[i] * z[j]
        out["joint"] = dict(
            result=paired(two, keys),
            both={
                k: int(sum((v[i] == y[i]) & (v[j] == y[j]))) for k, v in preds.items()
            },
            files=int(len(set(stems[i]))),
            same_guess=int(sum(p[i] == p[j])),
        )
        if len(set(stems[i])) > 2:
            out["joint"]["boot"] = boots(two, stems[i], keys)
    for k, m in rows.items():
        if m.any():
            r = out["subsets"][k] = paired(z[m], keys)
            if m.sum() >= 100:
                r["gap_ci"] = boots(z[m], stems[m], keys)["gap_ci"]
    out["ci_locked_seed"] = boots(z, stems, keys, True)
    out["ci_independent"] = boots(z, stems, keys)
    if part == "bp05":
        # Leave both mappings descriptive. No search over label permutations.
        out["swap_23"] = paired(hits(np.array([0, 1, 3, 2])[y]), keys)
        return out
    # Compare the precomputed statistics only after independent calculations.
    s = read(root / "transfer/primary.json")
    reg = out["ci_locked_seed"]
    sub = out["subsets"]["positive"]
    off = s["quality"]
    assert len(q) == 1667 and len(set(stems)) == 118 and len(set(dates)) == 3
    assert np.array_equal(y, [r["y"] for r in s["rows"]])
    assert np.array_equal(p, [r["choice"] for r in s["rows"]])
    assert np.array_equal(
        np.unique(stems, return_inverse=True)[1], [r["file"] for r in s["rows"]]
    )
    assert all(
        abs(n / len(q) - s["accuracy"][k]) < 1e-12
        for k, n in out["frequencies"].items()
    )
    assert (
        out["primary"]["best"] == s["best"] and sub["n"] == s["positive_intersections"]
    )
    assert off["both_fields"]["n"] == out["subsets"]["strict"]["n"]
    assert off["fully_overlapped"]["n"] == out["subsets"]["nested"]["n"]
    assert off["joint_pairs"] == len(pairs)
    assert all(
        off["pairs_both_correct"][k] == v for k, v in out["joint"]["both"].items()
    )
    assert all(
        out["active_rival_errors"][k] == v for k, v in off["co_caller_errors"].items()
    )
    assert np.allclose(out["macro"], s["macro"]["model"], atol=1.0e-12, rtol=0)
    for a, b in [
        (reg["drop"], s["leave_one_recording"]),
        (reg["gap_ci"], s["paired_95"]),
        (reg["accuracy_ci"], s["top1_95"]),
        (reg["equal_ci"], off["equal_files"]["ci"]),
    ]:
        assert np.allclose(a, b, rtol=0, atol=1.0e-12)
    out["passes"] = bool(
        out["primary"]["model"] >= 0.75
        and out["macro"] >= 0.70
        and out["primary"]["gap"] >= 0.05
        and reg["gap_ci"][0] > 0
        and out["wins"] >= 2
        and sub["n"] >= 500
        and sub["gap"] >= 0.05
        and np.mean(p == y) - np.mean(preds["shuffle"] == y) >= 0.2
    )
    assert out["passes"] == (s["decision"] == "GO")
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1])
    v = {k: solve(root, k) for k in ["bp02", "bp05"]}
    for k in v:
        print(k, v[k]["primary"], v[k]["ci_locked_seed"], flush=True)
    save("comparison", v)
