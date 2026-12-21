"""Did the on-body channels and the room array support the same track index?"""

import argparse, io, warnings, itertools
import numpy as np
from scipy import signal
from scipy.io import wavfile
from download import CASES, TARGET, data, select
from catalog import sha, save, read, PROJECT, HERE

HZ = 24414.0625
FILT = signal.butter(4, [450, 1200], fs=HZ, btype="bandpass", output="sos")
LOCK = HERE / "manifest.json"
RULE = HERE / "plan.lock.json"
REPORT = HERE / "measurements.json"
SCORE = HERE / "outcomes.json"


def hashes():
    keys = [
        "motion/" + v
        for v in ["cases.json", "catalog.py", "download.py", "audit.py", "PROTOCOL.md"]
    ]
    for k in (1, 2, 5):
        keys += [
            "calibrate/forecasts/bp0%d.output.npz" % k,
            "calibrate/bp0%d.reference.npy" % k,
        ]
    keys += ["bench/crosswalk.npz", "bench/waveforms.npz"]
    return {k: sha((PROJECT / k).read_bytes()) for k in keys}


def read_sensor(d):
    b = data(d).read_bytes()
    assert len(b) == d["size"] and sha(b) == d["digest"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", wavfile.WavFileWarning)
        rate, a = wavfile.read(io.BytesIO(b))
    m = 3 if d["k"] == 2 else 4
    assert (
        a.dtype == np.dtype("f4")
        and a.shape == (d["n"], m)
        and rate == 24414
        and np.isfinite(a).all()
    )
    return a.T.astype("d")


def measure(a, elapsed):
    # First and last samples lie close to 10 ms outside the supplied call.
    n = a.shape[1]
    t = (np.arange(n) + 0.5) / HZ - 0.010
    deep = (t >= 0.003) & (t < elapsed - 0.003)
    before = (t < -0.002) & (t >= -0.009)
    after = (t > elapsed + 0.002) & (t <= elapsed + 0.009)
    assert min(deep.sum(), before.sum(), after.sum()) > 0
    energy = signal.sosfiltfilt(FILT, a, axis=1) ** 2
    border = lambda x: energy[:, x].mean(1) + 1.0e-10
    score = energy[:, deep].mean(1) / np.sqrt(border(before) * border(after))
    power = np.abs(np.fft.rfft(a * np.hanning(n), axis=1)) ** 2
    freq = np.fft.rfftfreq(n, 1 / HZ)
    band = power[:, (freq > 450) & (freq < 1200)].mean(1)
    assert np.isfinite(band).all() and np.isfinite(score).all()
    same = [
        [i, j]
        for i, j in itertools.combinations(range(len(a)), 2)
        if np.array_equal(a[i], a[j])
    ]
    mag = score[np.argsort(score)[-2:]]
    return dict(
        body=int(score.argmax()),
        strong=bool(mag[-1] > 3 * mag[0] and mag[-1] > 3),
        band=int(band.argmax()),
        energy=np.round(score, 6).tolist(),
        silent=np.flatnonzero(a.std(1) < 1.0e-10).tolist(),
        duplicates=same,
    )


def counts(rows):
    a = np.array([r["label"] for r in rows])
    b = np.array([r["body"] for r in rows])
    c = np.array([r["pred"] for r in rows])
    f = np.array([r["band"] for r in rows])
    v = np.array([r["strong"] for r in rows])
    m = 3 if rows[0]["k"] == 2 else 4

    def table(x, y):
        return np.bincount(x * m + y, minlength=m * m).reshape(m, m).tolist()

    q = len(rows)

    def hits(x):
        return int(x.sum())

    # Holding the two marginals fixed gives the mean agreement under independent shuffling.
    expected = np.dot(np.bincount(b, minlength=m), np.bincount(c, minlength=m)) / q / q
    return dict(
        n=q,
        sources=len({r["source"] for r in rows}),
        supplied_vs_body=hits(a == b),
        supplied_vs_array=hits(a == c),
        array_vs_body=hits(b == c),
        supplied_vs_simple=hits(a == f),
        body_vs_simple=hits(f == b),
        agreement_if_scrambled=float(expected),
        strong=hits(v),
        strong_vs_label=hits(v & (a == b)),
        strong_vs_array=hits(v & (b == c)),
        body=np.bincount(b, minlength=m).tolist(),
        pred=np.bincount(c, minlength=m).tolist(),
        mutual=table(b, c),
        tag_table=table(a, b),
        tied_channels=sum(bool(x["duplicates"]) for x in rows),
        silent_channel=sum(bool(x["silent"]) for x in rows),
    )


def summary(rows):
    u = [r for r in rows if r["date"] == TARGET]
    old = [r for r in rows if r["k"] == 1 and r["date"] != TARGET]
    assert len(u) == 327 and len(old) == 384
    choose = lambda key, rows: {
        t: counts([r for r in rows if r[key] == t])
        for t in sorted({r[key] for r in rows})
    }
    groups = {str(k): counts([r for r in rows if r["k"] == k]) for k in (2, 5)}
    by_day = choose("date", rows)
    first = counts(old)
    second = counts(u)
    checks = dict(
        baseline=first["supplied_vs_body"] / len(old) >= 0.75,
        general=sum(
            d["supplied_vs_body"] / d["n"] >= 0.70
            for t, d in by_day.items()
            if t.startswith("2021") and t != TARGET
        )
        >= 6,
        clean=sum(bool(r["silent"] or r["duplicates"]) for r in u) < 0.1 * len(u),
        target=second["supplied_vs_body"] / len(u) >= 0.70,
        conflict=second["array_vs_body"] / len(u) <= 0.30,
        modal_elsewhere=max(second["pred"][1:]) / len(u) >= 0.60,
    )
    if all(checks.values()):
        verdict = "conflicting"
    elif (
        checks["baseline"]
        and checks["general"]
        and checks["clean"]
        and second["supplied_vs_body"] / len(u) <= 0.30
        and second["array_vs_body"] / len(u) >= 0.65
    ):
        verdict = "body_and_array"
    else:
        verdict = "unresolved"
    return dict(
        checks=checks,
        earlier=first,
        target=second,
        other_groups=groups,
        by_date=by_day,
        by_source=choose("source", u),
        finding=verdict,
    )


def self_test():
    rng = np.random.default_rng(12894)
    t = np.arange(3608) / HZ - 0.010
    for j in range(4):
        x = rng.normal(size=(4, len(t)))
        x[j] += np.sin(2 * np.pi * 911 * t) * 12 * ((t > 0.001) & (t < 0.125))
        d = measure(x, 0.126)
        assert d["body"] == d["band"] == j and d["strong"]
        assert measure(x[::-1], 0.126)["body"] == 3 - j
    print("Synthetic temporal and channel check passed")


def run(stage):
    self_test()
    if stage == "freeze":
        assert select() == read(CASES)
        save(LOCK, hashes())
        print(sha(LOCK.read_bytes()))
        return
    assert (
        read(LOCK) == hashes()
        and sha(LOCK.read_bytes()) in read(RULE)["snapshot"]["command"]
    )
    rows = []
    times = np.load(PROJECT / "bench" / "crosswalk.npz", allow_pickle=False)[
        "time"
    ].astype(float)
    for d in read(CASES):
        row = {k: d[k] for k in ["row", "date", "source", "k", "label", "pred"]}
        if stage != "score":
            a, b = times[d["row"]]
            rows.append(dict(row, **measure(read_sensor(d), b - a)))
    if stage == "score":
        rows = read(REPORT)
    result = summary(rows)
    if stage == "record":
        save(REPORT, rows)
        save(SCORE, result)
    assert rows == read(REPORT) and result == read(SCORE)
    print(
        result["finding"],
        result["checks"],
        result["earlier"],
        result["target"],
        sha(SCORE.read_bytes()),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage", choices=["freeze", "record", "check", "score"])
    run(a.parse_args().stage)
