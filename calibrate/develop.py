"""Descriptive model development on previously scored events. No new outcomes."""

import argparse
from studio import load
from arrays import fit, series, values
from mil import inputs, train, predict, meter
import numpy as np


def go(dev, steps):
    timer = meter.Meter(360, dev)
    items = []
    for k in (2, 5):
        b = load(k)
        early = b["days"] == min(b["days"])
        late = ~early
        cal = fit(series(b["cc"][early]), b["pos"][early])
        x = inputs(b, early, cal, dev)
        y = inputs(b, late, cal, dev)
        res = values(b["cc"][late], b["pos"][late], cal)
        items.append(
            (
                k,
                x,
                b["files"][early],
                b["days"][early],
                y,
                b["y"][late],
                res["smooth3"].astype(float),
            )
        )

    def score(p, y):
        correct = np.argmax(p, axis=1) == y
        return (
            round(100 * correct.mean(), 2),
            round(100 * np.mean([correct[y == j].mean() for j in np.unique(y)]), 2),
        )

    for k, x, files, days, *_ in items:
        for amp in [False, True]:

            def ev(model, step, v, t):
                print(
                    k,
                    amp,
                    step,
                    round(v, 5),
                    round(t["wall"], 2),
                    t["temperature"],
                    "C",
                    flush=True,
                )
                for j, _, _, _, val, y, raw in items:
                    p = predict(model, val)

                    def norm(v):
                        return (v - v.mean(1, keepdims=True)) / np.maximum(
                            v.std(), 1e-8
                        )

                    print(
                        "test",
                        j,
                        "physical",
                        score(raw, y),
                        "contrast",
                        score(p, y),
                        "mixed",
                        score(norm(raw) + norm(p), y),
                        flush=True,
                    )

            model, stats = train(x, files, days, 874312, steps, timer, amp, trace=ev)
    print(timer.step("done"), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a.add_argument("--steps", type=int, default=800)
    o = a.parse_args()
    go(o.device, o.steps)
