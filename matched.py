"""An extra matched rival. Give the tabular model the same maps as the frequency network."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits


def summaries(z):
    f = z[:, :, :6]
    w = np.exp(np.clip(z[:, :, 6:7], -3, 3))
    # Intervals relative to annotated crop, all candidates included.
    w = w / w.mean((-2, -1), keepdims=True)
    allx = []
    for s in [slice(None), slice(None, 5), slice(5, -5), slice(-5, None)]:
        u = f[:, :, :, s]
        r = w[:, :, :, s]
        allx.extend(
            [(r * u).mean((-2, -1)), u.mean((-2, -1)), u.std((-2, -1)), u.max((-2, -1))]
        )
    mass = (f * w).mean(-1)
    allx.extend(
        [mass.max(-1), mass.std(-1), mass.min(-1), (w * (f > 0.4)).mean((-2, -1))]
    )
    for s in [slice(0, 6), slice(6, 14), slice(14, None)]:
        allx.append((f[..., s] * w[..., s]).mean((-2, -1)))
    x = np.concatenate(allx, -1)
    return np.concatenate([x, x - x.mean(1, keepdims=True)], -1)


def design(x, z):
    v = x["features"]
    j = np.concatenate([summaries(z), v, v - v.mean(1, keepdims=True)], -1)
    return j.reshape(-1, j.shape[-1])


def fit(x, z, y):
    mask = (np.arange(z.shape[1])[None, :] == y[:, None]).reshape(-1)
    with threadpool_limits(1):
        m = HistGradientBoostingClassifier(
            max_leaf_nodes=15,
            min_samples_leaf=24,
            learning_rate=0.07,
            max_iter=135,
            l2_regularization=1.5,
            random_state=8173,
            early_stopping=False,
        )
        m.fit(design(x, z), mask)
    return m


def predict(m, x, z):
    with threadpool_limits(1):
        return m.predict_proba(design(x, z))[:, 1].reshape(z.shape[:2])


if __name__ == "__main__":
    from controls import cached
    from split import labels
    from tiles import load

    m = fit(cached("train"), load("train"), labels("train"))
    y = labels("tune")
    scores = predict(m, cached("tune"), load("tune"))
    print("Matched tabular accuracy", (scores.argmax(1) == y).mean())
