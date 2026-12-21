"""Candidate-wise controls. The label is the call around which the interval was cropped."""

from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
import numpy as np
from source import CACHE
from split import labels
from arrival import accuracy


def cached(s):
    with np.load(CACHE / f"{s}-features.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def design(x, kind):
    f = x[kind]
    return np.concatenate([f, f - f.mean(axis=1, keepdims=True)], -1).reshape(
        -1, f.shape[-1] * 2
    )


def train(x, y):
    birds = x["geo"].shape[1]
    b = (np.arange(birds)[None, :] == y[:, None]).reshape(-1)
    with threadpool_limits(1):
        pose = ExtraTreesClassifier(
            n_estimators=220,
            min_samples_leaf=6,
            max_features=0.4,
            random_state=8173,
            n_jobs=2,
        )
        pose.fit(design(x, "geo"), b)
        tree = HistGradientBoostingClassifier(
            max_leaf_nodes=15,
            min_samples_leaf=24,
            learning_rate=0.07,
            max_iter=135,
            l2_regularization=1.5,
            random_state=8173,
            early_stopping=False,
        )
        tree.fit(design(x, "features"), b)
    return pose, tree


def base(x, mod, ref):
    y = x["raw"]
    scores = dict(frequency=np.full(y.shape[:2], 0.0))
    scores["frequency"][:, int(np.bincount(ref).argmax())] = 1
    for k, n in enumerate(["phat", "soft", "latency", "fitted"]):
        scores[n] = y[:, :, k]
    with threadpool_limits(1):
        for k, name, m in zip(["geo", "features"], ["pose", "tree"], mod):
            scores[name] = m.predict_proba(design(x, k))[:, 1].reshape(y.shape[:2])
    return scores


if __name__ == "__main__":
    a = cached("train")
    y = labels("train")
    mod = train(a, y)
    for sp in ["train", "tune"]:
        scores = base(cached(sp), mod, y)
        y1 = labels(sp)
        print(sp, {k: round(accuracy(v, y1), 4) for k, v in scores.items()})
