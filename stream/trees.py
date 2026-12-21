"""An independent timing rival using the same real observations with context."""

import numpy as np
from threadpoolctl import threadpool_limits


def design(v):
    assert v.ndim == 2 and v.shape[1] == 57 and np.isfinite(v).all()
    energy = v[:, :16]
    flux = v[:, 16:32]
    summary = np.column_stack(
        [
            energy.reshape(len(v), 4, 4).mean(-1),
            flux.reshape(len(v), 4, 4).mean(-1),
            v[:, 32:37].std(1),
            v[:, 37:47].mean(1),
            v[:, 37:47].max(1),
            v[:, 47:].mean(1),
        ]
    )
    k = np.arange(len(v))
    return np.column_stack(
        [v, summary]
        + [
            summary - summary[np.clip(k + d, 0, len(v) - 1)]
            for d in (-10, -5, -2, 2, 5, 10)
        ]
    )


def unpack(model):
    a = []
    for group in model._predictors:
        tree = group[0].nodes
        assert not np.any(tree["is_categorical"])
        a.append(
            np.column_stack(
                [
                    tree[k]
                    for k in [
                        "is_leaf",
                        "feature_idx",
                        "num_threshold",
                        "left",
                        "right",
                        "value",
                    ]
                ]
            )
        )
    values = np.zeros((len(a), max(len(q) for q in a), 6), "d")
    for i, tree in enumerate(a):
        values[i, : len(tree)] = tree
    return values, model._baseline_prediction.item()


def estimate(x, trees, base):
    n = len(x)
    ix = np.zeros((len(trees), n), dtype=np.int32)
    rows = np.arange(n)
    groups = np.arange(len(trees))[:, None]
    for _ in range(18):
        h = trees[groups, ix]
        end = h[:, :, 0].astype(bool)
        if end.all():
            return float(base) + h[:, :, 5].sum(0)
        left = x[rows, h[:, :, 1].astype(int)] <= h[:, :, 2]
        ix = np.where(end, ix, np.where(left, h[:, :, 3], h[:, :, 4])).astype(np.int32)
    raise RuntimeError("tree depth")


def train(samples):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn import __version__

    select = []
    values = []
    for i, r in enumerate(samples):
        x = design(r["x"][: r["length"]])
        choose = slice(i % 3, None, 3)
        select.append(x[choose])
        values.append(r["y"][: r["length"]][choose])
    x = np.concatenate(select)
    y = np.concatenate(values)
    with threadpool_limits(limits=1):
        m = HistGradientBoostingRegressor(
            max_iter=96,
            max_leaf_nodes=15,
            min_samples_leaf=30,
            max_depth=8,
            learning_rate=0.075,
            l2_regularization=1.5,
            random_state=37792,
            early_stopping=False,
        )
        m.fit(x, y)
        trees, b = unpack(m)
        subset = x[:: max(1, len(x) // 900)]
        np.testing.assert_allclose(
            estimate(subset, trees, b), m.predict(subset), rtol=0, atol=1.0e-10
        )
    return dict(trees=trees, base=np.array(b)), dict(rows=len(y), sklearn=__version__)


def predict(x, net):
    return estimate(design(x), net["trees"], net["base"].item())
