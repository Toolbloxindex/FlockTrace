"""Kinematics, static pose and frame-difference rivals to a learned clip scorer."""

from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import numpy as np
from scipy.ndimage import uniform_filter


def stat(q):
    return np.concatenate(
        [
            a.reshape(*q.shape[:2], -1)
            for a in [q.mean(2), q.std(2), q.min(2), q.max(2)]
        ],
        -1,
    )


def motion(a):
    x = a.astype("f")
    speed = np.diff(x, axis=2)
    accel = np.diff(speed, axis=2)
    v = lambda t: np.linalg.norm(t, axis=-1)
    features = [
        stat(v(speed)),
        stat(v(accel)),
        stat(v(x - x[:, :, 3:4])),
        stat(v(np.diff(x, axis=3))),
    ]
    for j, k in [(0, 1), (1, 2), (0, 2), (3, 2)]:
        rel = x[:, :, :, j] - x[:, :, :, k]
        features.extend([stat(v(np.diff(rel, axis=2))), stat(v(rel))])
    return np.concatenate(features, axis=-1)


def posture(a):
    x = a[:, :, 4].astype("f")
    s = x.shape[:2]
    rel = x - x[:, :, 2:3]
    d = np.linalg.norm(x[:, None, :, 2] - x[:, :, None, 2], axis=-1)
    return np.concatenate(
        [
            x.reshape(*s, -1),
            rel.reshape(*s, -1),
            np.linalg.norm(np.diff(x, axis=2), axis=-1),
            d.sum(2, keepdims=True) / (s[1] - 1),
            np.sort(d, axis=2)[:, :, 1:2],
        ],
        axis=-1,
    )


def camera(pixels):
    # Per-view, per-region motion magnitudes and radial comparisons.
    v = pixels.astype("f")
    fr = np.abs(np.diff(v, axis=3))
    out = []
    basic = {}
    for j in [0, 11, 18]:
        sl = slice(j, 56 - j)
        d = fr[..., sl, sl]
        im = v[..., sl, sl]
        cm = d.mean((-2, -1)).transpose(0, 1, 3, 2)
        basic[j] = cm.mean(-1).mean(-1)
        out += [
            stat(cm),
            stat((d > 7).mean((-2, -1)).transpose(0, 1, 3, 2)),
            stat((d * d).mean((-2, -1)).transpose(0, 1, 3, 2)),
            stat(im.std((-2, -1)).transpose(0, 1, 3, 2)),
        ]
    avg = fr.mean((-2, -1))
    local = uniform_filter(fr, size=(1, 1, 1, 1, 5, 5), mode="nearest")
    peak = local.max((-2, -1))
    out.extend(
        [
            stat((peak / (avg + 1.0)).transpose(0, 1, 3, 2)),
            stat(peak.transpose(0, 1, 3, 2)),
        ]
    )
    return dict(
        pixel=np.concatenate(out, -1),
        movement=np.log(0.1 + basic[0]),
        center=np.log(0.1 + basic[18]),
        ratio=np.log(0.5 + basic[18]) - np.log(0.5 + basic[0]),
    )


def engineered(d):
    p = d["position"]
    u = [motion(p)] + [motion(d["xy"][:, :, v]) for v in range(2)]
    pose = posture(p)
    vel = np.concatenate(u, -1)
    tables = [camera(d["luma"][i : i + 32]) for i in range(0, len(p), 32)]
    cam = {k: np.concatenate([v[k] for v in tables]) for k in tables[0]}
    head = np.linalg.norm(np.diff(p[:, :, :, 0], axis=2), axis=-1).mean(2)
    return dict(
        pose=pose, kinematic=vel, both=np.concatenate([pose, vel], -1), head=head, **cam
    )


def classifiers(seed=11827):
    return [
        (
            "forest",
            ExtraTreesClassifier(
                n_estimators=180, min_samples_leaf=4, random_state=seed, n_jobs=1
            ),
        ),
        (
            "boost",
            HistGradientBoostingClassifier(
                max_iter=70,
                max_leaf_nodes=9,
                learning_rate=0.055,
                l2_regularization=1.5,
                random_state=seed,
                early_stopping=False,
            ),
        ),
        ("linear", LogisticRegression(alpha=40.0, max_iter=600)),
    ]


def matrix(x, y):
    i = np.arange(len(y))
    return np.stack([x[i, y], x[i, y[i ^ 1]]], axis=1).reshape(len(y) * 2, -1), np.tile(
        [1, 0], len(y)
    )


def evaluate(train, y, target):
    out = {k: target[k] for k in ("head", "movement", "center", "ratio")}
    for k in ("pose", "kinematic", "both", "pixel", "all"):

        def choose(x):
            if k == "all":
                return np.concatenate([x["both"], x["pixel"]], axis=-1)
            return x[k]

        x, t = matrix(choose(train), y)
        z = choose(target)
        scaler = StandardScaler().fit(x)
        x = scaler.transform(x)
        v = scaler.transform(z.reshape(-1, z.shape[-1]))
        for tag, clf in classifiers():
            clf.fit(x, t)
            out[k + "_" + tag] = clf.predict_proba(v)[:, 1].reshape(z.shape[:2])
    return out
