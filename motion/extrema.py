"""Descriptive post-hoc boundary-value check. No identity conclusions."""

import numpy as np

import argparse
from audit import REPORT, HERE, read_sensor, save, read, CASES, TARGET, sha


def characterize(group):
    x = group[0][1].shape[0]
    num = np.zeros(x, dtype=int)
    edge = np.zeros(x, dtype=int)
    full = np.zeros(x, dtype=int)
    nearly = np.zeros(x, dtype=int)
    flat = np.zeros(x, dtype=int)
    extreme = np.zeros(x, float)
    other_flat = 0
    repeats = []
    for d, w in group:
        assert len(w) == x
        at = np.abs(w) == 750000.0
        constant = np.ptp(w, axis=1) == 0
        all_at = at.all(1)
        num += w.shape[1]
        edge += at.sum(1)
        full += all_at
        nearly += at.mean(1) >= 0.90
        flat += constant
        other_flat += int((constant & ~all_at).sum())
        extreme = np.maximum(extreme, np.abs(w).max(1))
        if d["date"] == TARGET:
            repeats.append(
                dict(
                    row=d["row"],
                    n=w.shape[1],
                    extrema=at.sum(1).tolist(),
                    flat=constant.tolist(),
                )
            )
    return dict(
        n=len(group),
        absolute_maximum=extreme.tolist(),
        constant=flat.tolist(),
        entirely_at_limit=full.tolist(),
        at_least_nine_tenths=nearly.tolist(),
        other_constants=other_flat,
        total=num.tolist(),
        at_limit=edge.tolist(),
        per_example=repeats,
    )


def count(record):
    cases = read(CASES)
    d = [(r, read_sensor(r)) for r in cases]
    assert len(d) == 834
    rows = {r["row"]: r for r in read(REPORT)}
    for r, x in d:
        assert np.array_equal(
            np.flatnonzero(x.std(1) < 1e-10), rows[r["row"]]["silent"]
        )
    out = {}
    for k in ["target", "previous", "bp02", "bp05"]:

        def select(r):
            return (
                "bp0" + str(r["k"])
                if r["k"] != 1
                else ("target" if r["date"] == TARGET else "previous")
            )

        out[k] = characterize([(r, x) for r, x in d if select(r) == k])
        print(k, {s: v for s, v in out[k].items() if s != "per_example"})
    p = HERE / "extrema.json"
    if record:
        save(p, out)
    assert out == read(p)
    print(sha(p.read_bytes()))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--record", action="store_true")
    count(a.parse_args().record)
