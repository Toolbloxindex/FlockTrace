"""Camera-free location estimators with the same first calibration day and test input."""

from samples import train_path, unpacked, expand
from locate import radio, np, cKDTree
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

LOOKUPS = ["nearest", "median5", "kernel8", "kernel32", "kernel64", "standard16"]
TREES = ["forest_mean", "forest_median", "forest_peak", "boosted"]
CONVENTIONAL = LOOKUPS + TREES


def mode(loc, weights, radius, bins=160):
    # Choose the densest candidate sphere in each lookup, then refine within that sphere.
    out = []
    for i in range(0, len(loc), bins):
        t = loc[i : i + bins].astype(float)
        w = weights[i : i + bins]
        v = t - t[:, 0:1]
        sq = (v * v).sum(-1)
        ds = np.maximum(
            0.0, sq[:, :, None] + sq[:, None] - 2.0 * (v @ v.transpose(0, 2, 1))
        )
        evidence = np.exp(ds * (-0.5 / radius**2)) * w[:, None]
        j = evidence.sum(2).argmax(1)
        prob = evidence[np.arange(len(t)), j]
        out.append((prob[:, :, None] * t).sum(1) / prob.sum(1, keepdims=True))
    return np.concatenate(out)


def neighborhood(x, y, q):
    d, j = cKDTree(x).query(q, k=64, workers=1)
    z = y[j]
    answer = dict(nearest=z[:, 0], median5=np.median(z[:, :5], axis=1))
    for n, radius, temp in [(8, 35.0, 0.22), (32, 30.0, 0.13), (64, 52.0, 0.37)]:
        w = np.exp((d[:, :1] - d[:, :n]) / temp)
        answer["kernel" + str(n)] = mode(z[:, :n], w, radius)
    scale = np.maximum(0.075, x.std(0))
    dist, index = cKDTree(x / scale).query(q / scale, k=16, workers=1)
    score = np.exp((dist[:, :1] - dist) / 0.35)
    answer["standard16"] = mode(y[index], score, 36.0)
    return answer


def trees(x, y, q, j):
    model = ExtraTreesRegressor(
        n_estimators=96,
        max_features=0.8,
        random_state=23267 + j,
        n_jobs=1,
        min_samples_leaf=2,
    )
    model.fit(x, y)
    v = np.stack([m.predict(q) for m in model.estimators_], axis=1)
    out = dict(
        forest_mean=v.mean(1),
        forest_median=np.median(v, axis=1),
        forest_peak=mode(v, np.ones(v.shape[:2]), 42.0),
    )
    del model
    out["boosted"] = np.stack(
        [
            HistGradientBoostingRegressor(
                loss="absolute_error",
                learning_rate=0.10,
                max_iter=150,
                max_leaf_nodes=31,
                l2_regularization=0.3,
                early_stopping=False,
                random_state=79445 + j,
            )
            .fit(x, y[:, axis])
            .predict(q)
            for axis in range(3)
        ],
        axis=-1,
    )
    return out


def run(a, query, part="all"):
    x = radio(a["rf"], "both")
    q = radio(query, "both")
    preds = {}
    with threadpool_limits(limits=1):
        for j in range(q.shape[1]):
            u = x[:, j]
            y = a["pos"][:, j]
            target = q[:, j]
            vals = {}
            if part in ("all", "spatial"):
                vals.update(neighborhood(u, y, target))
                vals["median_device"] = np.broadcast_to(
                    np.median(y, axis=0), (len(q), 3)
                )
            if part in ("all", "ensemble"):
                vals.update(trees(u, y, target, j))
            for name, p in vals.items():
                preds.setdefault(name, []).append(p)
            print("Conventional", part, "tag", j, flush=True)
    return {k: np.stack(z, axis=1).astype("f") for k, z in preds.items()}
