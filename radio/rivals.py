"""Single-frame rival models, trained on calibration data only."""

import numpy as np
from scipy.spatial import cKDTree
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from lookup import vector, dist, training


def nearest(bank, q):
    # KDE proxy, in location only or location + orientation.
    out = {}
    for k in ("xyz", "orient"):
        f = lambda p: p["pos"] / 110.0 if k == "xyz" else vector(p)
        a, b = f(bank), f(q)
        n, m, dim = b.shape
        r = []
        for j in range(m):
            d = cKDTree(a[:, j]).query(b.reshape(-1, dim), k=24, workers=1)[0]
            r.append(-np.log(0.015 + d.mean(1)).reshape(n, m))
        out["occupy_" + k] = np.stack(r, axis=1)
    return out


def view(z, mode):
    p = z["pose"].astype(float)
    if mode == "where":
        return p[:, :, 2]
    n, m = p.shape[:2]
    rel = p - p[:, :, 2:3]
    a, b = np.triu_indices(5, 1)
    lens = dist(p[:, :, a] - p[:, :, b])
    proximity = dist(p[:, None, :, 2] - p[:, :, None, 2])
    return np.concatenate(
        [
            p.reshape(n, m, -1),
            rel.reshape(n, m, -1),
            lens,
            np.sort(proximity, axis=2)[:, :, 1:],
        ],
        axis=-1,
    )


def optics(bank):
    n, m = bank["pos"].shape[:2]
    y = np.tile(np.arange(m), n)
    fits = {}
    for mode in ("where", "bones"):
        x = view(bank, mode).reshape(n * m, -1)
        clf = ExtraTreesClassifier(
            n_estimators=180, min_samples_leaf=4, n_jobs=1, random_state=371865
        )
        fits["forest_" + mode] = (mode, clf.fit(x, y))
        if mode == "bones":
            tree = HistGradientBoostingClassifier(
                max_iter=96,
                learning_rate=0.075,
                max_leaf_nodes=15,
                min_samples_leaf=24,
                l2_regularization=1.5,
                random_state=371865,
                early_stopping=False,
            )
            fits["boost_bones"] = (mode, tree.fit(x, y))
    return fits


def visual_scores(fits, q):
    n, m = q["pos"].shape[:2]
    out = {}
    for name, (mode, clf) in fits.items():
        z = view(q, mode).reshape(n * m, -1)
        p = clf.predict_proba(z).reshape(n, m, m).transpose(0, 2, 1)
        out[name] = np.log(np.maximum(1e-8, p))
    return out


def aggregate(x):
    # Joint neighborhoods. Include permutation-equivariant context in each direction.
    n, m = x.shape[:2]
    z = np.concatenate(
        (x[..., 0, :], x.mean(-2), x.max(-2), x.min(-2)), axis=-1
    ).reshape(n, m, m, -1)
    mean = z - z.mean(1, keepdims=True)
    other = z - z.mean(2, keepdims=True)
    return np.concatenate((z, mean, other), -1).reshape(n * m * m, -1)


def setup(bank):
    v = training(bank, "both")
    n, m = v.shape[:2]
    y = np.tile(np.eye(m, dtype="i").ravel(), n)
    model = HistGradientBoostingClassifier(
        max_iter=135,
        learning_rate=0.079,
        max_leaf_nodes=13,
        min_samples_leaf=36,
        l2_regularization=1.5,
        random_state=65109,
        early_stopping=False,
    )
    return model.fit(aggregate(v), y)


def boosted(clf, v):
    return clf.decision_function(aggregate(v)).reshape(v.shape[:3])
