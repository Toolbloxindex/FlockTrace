"""Known synthetic delays, smooth objective and paired-resampling tests. No new caller slots."""

from forecast import (
    swapped,
    reverse,
    series,
    fit,
    value,
    names,
    load,
)
from arrays import reference, delays, R
from evaluate import boot, metrics
import numpy as np


def synthetic():
    rng = np.random.default_rng(3127)
    n = 380
    xy = rng.uniform([260, -1520, 235], [1120, -1000, 620], size=(n, 4, 3))
    y = rng.integers(4, size=n)
    params = reference()
    params["offsets"] = [0, 0.75, 9.25, 1.3, 11.3]
    x = delays(xy, params)[np.arange(n), y]
    l = np.arange(-R, R + 1)
    w = np.exp(-0.5 * ((l - x[..., None]) / 0.96) ** 2)
    cc = w[:, None] + 0.025 * rng.normal(size=(n, 2, 10, len(l)))
    config = fit(series(cc), xy, rigid=True)
    assert np.max(abs(np.asarray(config["offsets"]) - params["offsets"])) < 0.10
    scores = value(cc, xy, config)
    assert (scores.argmax(1) == y).mean() > 0.995
    assert np.allclose(scores[:, ::-1], value(cc, xy[:, ::-1], config))
    assert np.array_equal(reverse(reverse(cc)), cc)
    assert (value(reverse(cc), xy, config).argmax(1) == y).mean() < 0.35
    h = fit(series(cc), xy[:, ::-1], rigid=True)
    assert np.max(abs(np.asarray(h["offsets"]) - config["offsets"])) < 0.001
    print("Synthetic delay and ordering tests passed")


def bootstrap():
    f = np.array(["a", "a", "b", "b", "b", "c"])
    cols = ["x", "a", "b"]
    hits = np.array([[1, 0, 1], [1, 1, 1], [0, 1, 1], [1, 0, 1], [0, 1, 0], [1, 1, 1]])
    results = boot(f, hits, cols, 2, 100)
    rng = np.random.default_rng(952731 + 2)
    counts = rng.multinomial(3, np.full(3, 1 / 3), size=100)
    for i, w in enumerate(counts):
        copies = np.repeat(["a", "b", "c"], w)
        table = [hits[f == k] for k in copies]
        assert np.allclose(results["call"][i], np.concatenate(table).mean(0))
        assert np.allclose(
            results["recording"][i], np.mean([v.mean(0) for v in table], axis=0)
        )
    print("Paired resampling agrees with explicit file copies")


def structural():
    for k in [1, 2, 5]:
        b = load(k)
        for t in (b["files"][:512], b["files"][512:]):
            ix = swapped(t)
            assert np.array_equal(np.sort(ix), np.arange(len(t))) and np.all(t != t[ix])
        # Feed invented labels and deterministic trick scores to the scoring code.
        n = len(b["pos"]) - 512
        m = b["pos"].shape[1]
        cols = names(m)
        calls = np.zeros((n, len(cols)), dtype="i1")
        y = (np.arange(n) % m).astype("i1")
        physical = np.eye(m)[y]
        calls[:, 0] = y
        d = metrics(k, b["rows"][512:], calls, cols, physical, y, reps=200)
        assert d["decision"] == "PASS"
        weak = metrics(k, b["rows"][512:], calls, cols, physical, (y + 1) % m, reps=200)
        assert weak["decision"] == "STOP"
        print(k, n, len(cols), "synthetic PASS and STOP checked")


if __name__ == "__main__":
    synthetic()
    bootstrap()
    structural()
