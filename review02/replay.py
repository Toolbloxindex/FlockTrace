"""NumPy CPU replay of all six frozen scorers, plus time-crop sensitivity."""

import sys
import numpy as np
from scipy.special import expit
from inputs import Path, FS, SIZES, batch, read, save, records
from front import extract

DELAY = ["first", "direct", "replica"]
TILES = ["tile", "west", "east"]
PHASE = ["phat", "soft", "latency", "fitted"]


def network(w, n, x, aux=None, geo=None):
    def stage(v, key, stride=1):
        a = w[key + ".0.weight"]
        ndim = a.ndim - 2
        pad = [(0, 0)] + [(s // 2, s // 2) for s in a.shape[2:]] + [(0, 0)]
        z = np.lib.stride_tricks.sliding_window_view(
            np.pad(v, pad), a.shape[2:], axis=tuple(range(1, ndim + 1))
        )
        if ndim == 2:
            z = z[:, :, ::stride]
        t = z.reshape(-1, a[0].size) @ a.reshape(len(a), -1).T
        bn = lambda s: w[key + ".1." + s]
        scale = bn("weight") / np.sqrt(bn("running_var") + 1.0e-5)
        t = (t - bn("running_mean")) * scale + bn("bias")
        return (t * expit(t)).reshape(*z.shape[: ndim + 1], len(a))

    def compete(v):
        q = v.reshape(-1, n, *v.shape[1:])
        return np.concatenate(
            [v, (q - q.mean(axis=1, keepdims=True)).reshape(v.shape)], axis=-1
        )

    t = np.linspace(-1, 1, 24, dtype="f")
    if geo is not None:
        for j in range(4):
            x = stage(x, "beam." + str(j), 1 if j == 0 else 2)
        x = x.transpose(0, 1, 3, 2).reshape(len(x), 24, -1)
        phase = np.stack([t, abs(t), np.cos(t * 3.14), np.sin(t * 3.14)], axis=-1)
        v = np.concatenate(
            [x, stage(aux, "cue"), np.broadcast_to(phase, (len(x), 24, 4))], axis=2
        )
        v = compete(stage(stage(v, "time.0"), "time.1"))
        for j in range(3):
            v = stage(v, "compete." + str(j))
        axes = 1
        key = "final."
    else:
        freq = np.linspace(-1, 1, 32, dtype="f")
        grid = np.stack(np.broadcast_arrays(freq[None, :], t[:, None]), axis=-1)
        v = np.concatenate([x, np.broadcast_to(grid, (*x.shape[:-1], 2))], axis=3)
        for i, stride in enumerate([1, 2, 1, 2, 2]):
            v = stage(v, "f." + str(i), stride)
        v = compete(v)
        for i in [0, 1, 3]:
            v = stage(v, "t." + str(i))
        axes = (1, 2)
        key = "score."
    seq = [
        v.mean(axis=axes),
        v.max(axis=axes),
        v[:, :6].mean(axis=axes),
        v[:, 6:-6].mean(axis=axes),
        v[:, -6:].mean(axis=axes),
    ]
    if w[key + "0.weight"].shape[1] > 160:
        seq.append(geo.clip(-4, 4))
    t = np.concatenate(seq, axis=1) @ w[key + "0.weight"].T + w[key + "0.bias"]
    y = (t * expit(t)) @ w[key + "3.weight"].T + w[key + "3.bias"]
    return y.reshape(-1, n)


def score(data, w, n, cal, trim):
    output = []
    a, b = trim
    for i in range(0, len(data), 12):
        items = [
            extract(x[:, a : x.shape[1] - b], pose, cal) for x, pose in data[i : i + 12]
        ]
        x, aux, geo, z = [np.concatenate(v) for v in list(zip(*items))[:4]]
        fields = {k: network(w[k], n, x, aux, geo) for k in DELAY}
        fields.update({k: network(w[k], n, z) for k in TILES})
        fields["arrival"] = sum(fields[k] for k in DELAY) / 3
        fields["spectral"] = sum(fields[k] for k in TILES) / 3
        fields["model"] = (fields["arrival"] + 2 * fields["spectral"]) / 3
        profiles = np.stack([v[4] for v in items])
        fields.update({k: profiles[:, j].mean(axis=2) for j, k in enumerate(PHASE)})
        fields["fitted_profile"] = profiles[:, 3]
        fields["time"] = np.stack([v[5] for v in items])
        output.append(fields)
    return {k: np.concatenate([s[k] for s in output]) for k in output[0]}


def run(root, part):
    q, _, _ = records(root, part)
    n = SIZES[part]
    data = [
        (r["audio"], r["keypoints_3d"])
        for r in batch(root, part, ["audio", "keypoints_3d"])
    ]
    y = np.array([r["slot"] for r in q])
    pos = np.array([r["overlap"] > 0 for r in q])
    nest = np.array([r["nested"] for r in q])
    ref = read(root / "transfer/predictions.json")[part]["scores"]
    model = np.array(ref["model"]).argmax(axis=1)
    cal = read(root / "frozen/calibration.json")
    w = {}
    for k in DELAY + TILES:
        with np.load(root / ("frozen/" + k + "/weights.npz"), allow_pickle=False) as t:
            w[k] = dict(t)
    out = {}
    crops = {
        "0": (0, 0),
        "5": (5, 5),
        "10": (10, 10),
        "early": (0, 10),
        "late": (10, 0),
    }
    for mode, crop in crops.items():
        if part != "bp02" and mode != "0":
            continue
        trim = tuple(round(FS * ms / 1000) for ms in crop)
        z = score(data, w, n, cal, trim)
        p = z["model"].argmax(axis=1)
        if mode == "0":
            checks = {}
            for k in DELAY + TILES + PHASE + ["arrival", "spectral", "model"]:
                f = np.array(ref[k])
                diff = abs(z[k] - f).max()
                disagree = np.count_nonzero(z[k].argmax(axis=1) != f.argmax(axis=1))
                err = np.max(abs(z[k] - f), axis=1)
                checks[k] = dict(
                    maximum_error=diff,
                    disagree=disagree,
                    above_2e_4=int(sum(err > 0.0002)),
                    row_at_max=int(err.argmax()),
                    median=float(np.median(err)),
                    q99=float(np.quantile(err, 0.99)),
                )
                if k == "model":
                    assert disagree == 0, (part, k, checks[k])
            out["checks"] = checks
            # Geometry-only localizer on windows inside the focal interval,
            # excluding +/-10.5 ms around every other timed call and both edges.
            obs = np.zeros((n, n), int)
            for i, r in enumerate(q):
                t = z["time"][i] + r["a"]
                ok = (t >= r["a"] + 0.0105) & (t < r["b"] - 0.0105)
                for _, _, a, b in r["others"]:
                    ok &= (t < a - 0.0105) | (t >= b + 0.0105)
                if ok.sum() >= 2:
                    pick = z["fitted_profile"][i][:, ok].mean(axis=1).argmax()
                    obs[y[i], pick] += 1
            out["solo_fitted_matrix"] = obs
        out[mode] = dict(
            right=int(sum(p == y)),
            changes=int(sum(p != model)),
            gained=int(sum((p == y) & (model != y))),
            lost=int(sum((p != y) & (model == y))),
            positive=int(sum((p == y) & pos)),
            nested=int(sum((p == y) & nest)),
            by_slot=np.bincount(y[p == y], minlength=n),
        )
        print(part, mode, out[mode], flush=True)
    save("replay_" + part, out)


if __name__ == "__main__":
    for part in ("bp05", "bp02"):
        run(Path(sys.argv[1]), part)
