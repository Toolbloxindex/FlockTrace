"""Prespecified caller test. Separate microphone-only forecasting from label access."""

import json
import numpy as np
from scipy.special import softmax
from split import groups, select, labels, decode, RATE

RIVALS = ["frequency", "phat", "soft", "latency", "fitted", "pose", "tree", "matched"]


def read(p):
    return json.loads(p.read_bytes())


def interval(a):
    return np.quantile(a, [0.025, 0.975]).tolist()


def by_group(hits, keys, indices=None):
    out = {}
    ix = np.arange(len(keys)) if indices is None else indices
    for k in sorted(set(keys)):
        rows = ix[np.array(keys)[ix] == k]
        if len(rows):
            out[k] = dict(
                n=len(rows),
                accuracy={nm: float(h[rows].mean()) for nm, h in hits.items()},
            )
    return out


def event_times(part):
    fields = [
        "bird_color",
        "vocalizer_idx",
        "event_onset_sec",
        "event_offset_sec",
        "overlap_callers",
        "overlap_count",
        "overlap_caller_onset_sec",
        "overlap_caller_offset_sec",
        "overlap_caller_bird_colors",
    ]
    identities = {}
    lengths = []
    extra = []
    for s in select(part, fields):
        co = s["bird_color"]
        a = s["event_onset_sec"]
        b = s["event_offset_sec"]
        assert identities.setdefault(int(s["vocalizer_idx"]), co) == co
        t = list(
            zip(
                s["overlap_caller_bird_colors"],
                s["overlap_caller_onset_sec"],
                s["overlap_caller_offset_sec"],
                strict=True,
            )
        )
        assert (co, a, b) in t and b > a
        assert (
            co in s["overlap_callers"]
            and len(s["overlap_callers"]) == s["overlap_count"]
        )
        lengths.append(b - a)
        other = [min(b, v) - max(a, u) for c, u, v in t if c != co]
        extra.append(max(other or [-99]))
    assert len(identities) == len(set(identities.values()))
    return identities, np.array(extra), np.array(lengths)


def vibration(part):
    # Simple on-body consistency diagnostic. This signal is never used for prediction.
    rows = []
    for t in select(part, ["accelerometer"]):
        v = decode(t["accelerometer"])
        f = np.fft.rfftfreq(v.shape[1], 1 / RATE)
        p = abs(np.fft.rfft(v * np.hanning(v.shape[1]), axis=1)) ** 2
        rows.append(p[:, (f > 450) & (f < 1200)].mean(1))
    return np.stack(rows)


def analyze(part, result, seed=556017, iterations=20000):
    scores = {k: np.asarray(z) for k, z in result["scores"].items()}
    y = labels(part)
    dates, stems = zip(*groups(part))
    n = len(y)
    ids, over, lengths = event_times(part)
    assert max(abs(np.asarray(result["lengths"]) / RATE - lengths - 0.02)) < 0.001
    assert np.isfinite(over).all() and all(
        z.shape == scores["model"].shape and np.isfinite(z).all()
        for z in scores.values()
    )
    k = scores["model"].shape[-1]
    assert n == scores["model"].shape[0] and (y >= 0).all() and (y < k).all()
    truth = [ids[int(u)] for u in y]
    hits = {key: (v.argmax(1) == y).astype(float) for key, v in scores.items()}
    body = vibration(part)
    assert body.shape == (n, k)
    hits["body_band"] = (body.argmax(1) == y).astype(float)
    full = {key: float(v.mean()) for key, v in hits.items()}
    best = max(RIVALS, key=full.get)
    acc = full["model"]
    margin = acc - full[best]
    dg = by_group(hits, dates)
    bg = by_group(hits, truth)
    day_wins = sum(
        day["accuracy"]["model"] > max(day["accuracy"][a] for a in RIVALS)
        for day in dg.values()
    )
    # Keep all rows of a source file together when resampling.
    unqs, ix = np.unique(stems, return_inverse=True)
    m = len(unqs)
    sums = np.stack(
        [
            np.bincount(ix, weights=hits[t])
            for t in ["model", *RIVALS, "without", "tile"]
        ]
    )
    count = np.bincount(ix)
    choices = np.random.default_rng(seed).multinomial(
        m, np.full(m, 1.0 / m), size=iterations
    )
    draw = (choices @ sums.T) / (choices @ count)[:, None]
    advantage = draw[:, 0] - draw[:, 1 : 1 + len(RIVALS)].max(1)
    d = interval(advantage)
    leave = (sums.sum(1, keepdims=True) - sums) / (n - count[None])
    gap = leave[0] - leave[1 : 1 + len(RIVALS)].max(0)
    useful = n >= 160 and m >= 20
    tests = dict(
        adequate=useful,
        accuracy=acc >= 0.60,
        margin=margin >= 0.05,
        bootstrap=d[0] > 0,
        daily=day_wins >= 2,
        shuffle=acc - full["shuffle"] >= 0.08,
    )
    conditions = np.select(
        [over < -3, over <= 0.0, over < 0.02],
        ["no-other-listed", "near", "below20ms"],
        default="atLeast20ms",
    ).tolist()
    sub = by_group(hits, conditions)
    true = np.flatnonzero(over > 0)
    if len(true):
        sub["positive"] = dict(
            n=len(true), accuracy={nm: float(h[true].mean()) for nm, h in hits.items()}
        )
    pred = scores["model"].argmax(1)
    conf = softmax(scores["model"], axis=1).max(1)
    out = dict(
        part=part,
        n=n,
        dimensions=k,
        recordings=m,
        chance=1 / k,
        positive_intersections=len(true),
        by_duration=sub,
        accuracy=full,
        days=dg,
        identity=bg,
        macro={
            nm: float(np.mean([v["accuracy"][nm] for v in bg.values()])) for nm in hits
        },
        margin=margin,
        best=best,
        paired_95=d,
        top1_95=interval(draw[:, 0]),
        tile_minus_without_95=interval(draw[:, -1] - draw[:, -2]),
        leave_one_recording=[float(gap.min()), float(gap.max())],
        days_won=day_wins,
        tests=tests,
        decision="INCONCLUSIVE"
        if not useful
        else ("PROMISING" if all(tests.values()) else "STOP"),
        rows=[
            dict(
                row=i,
                day=dates[i],
                file=int(ix[i]),
                y=int(y[i]),
                choice=int(pred[i]),
                confidence=float(conf[i]),
                overlap=conditions[i],
                seconds=float(lengths[i]),
                other_seconds=float(over[i]) if over[i] > -3 else None,
                body=int(np.argmax(body[i])),
            )
            for i in range(n)
        ],
    )
    return out


def show(z):
    print(
        "Rows, recordings, distinct overlap >0",
        z["n"],
        z["recordings"],
        z["positive_intersections"],
    )
    print("Accuracy", {k: round(v, 5) for k, v in z["accuracy"].items()})
    print(
        "Daily",
        [
            (
                k,
                v["n"],
                round(v["accuracy"]["model"], 4),
                round(max(v["accuracy"][p] for p in RIVALS), 4),
            )
            for k, v in z["days"].items()
        ],
    )
    print(
        "Strongest",
        z["best"],
        "margin",
        z["margin"],
        z["paired_95"],
        "decision",
        z["decision"],
        z["tests"],
    )
