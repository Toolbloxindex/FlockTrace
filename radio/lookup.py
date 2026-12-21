"""Reference lookup for radio-based track assignment. One observation per scene."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp
from antenna import features, sha
import itertools

ORDER = {1: [0, 1, 2, 3], 2: [0, 1, 2], 5: [0, 1, 3, 2]}
KINDS = ["both", "power", "phase"]
K = 16


def unit(u):
    return u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1.0e-6)


def packet(d, k, known):
    # Sort unknown tracks lexicographically by position. Training calibration has fixed identity.
    n = len(d["length"])
    m = len(ORDER[k])
    i = d["length"].cumsum() - (d["length"] + 1) // 2
    poses = d["pose"][i].astype(float)
    p = poses[:, :, 2]
    j = (
        np.broadcast_to(ORDER[k], (n, m))
        if known
        else np.lexsort((p[:, :, 2], p[:, :, 1], p[:, :, 0]), axis=1)
    )
    rig = np.concatenate([unit(poses[:, :, 1] - p), unit(poses[:, :, 3] - p)], axis=-1)
    rows = np.arange(n)[:, None]
    return dict(
        pos=p[rows, j],
        axis=rig[rows, j],
        radio=d["rf"][i].astype(float),
        file=d["recording"],
    ), j


def part(x, i):
    return {k: v[i] for k, v in x.items()}


def radio(z, kind):
    assert kind in KINDS
    f = features(z)
    p = f["power"] / 6.0
    h = f["phase"]
    if kind == "power":
        return p
    if kind == "phase":
        return h
    return np.concatenate([h, p], axis=-1)


def match(scores):
    n, m = scores.shape[:2]
    choices = np.array(list(itertools.permutations(range(m))))
    values = scores[:, np.arange(m), choices].sum(-1)
    j = values.argsort(kind="stable")
    return choices[j[:, -1]], np.take_along_axis(values, j[:, -2:], axis=1)


def correct(scores, order, k):
    pred = match(scores)[0]
    return np.take_along_axis(order, pred, axis=1) == np.array(ORDER[k])


def vector(z):
    return np.concatenate([z["pos"] / 110.0, z["axis"] / 0.8], axis=-1)


def dist(a):
    return np.sqrt((a * a).sum(-1))


def evidence(a, r, d, g, fwd):
    # Rotation-invariant physical errors in radio and optical neighborhoods.
    # Radio features have dimension 4,12,16 for power,phase,joint respectively.
    p = dist(d)
    f = dist(g)
    flat = np.min(p, axis=-1, keepdims=True)
    total = dist(a)
    direction = dist(r)
    angle1 = dist(r[..., :3])
    angle2 = dist(r[..., 3:])
    ed = np.max(np.abs(d), axis=-1)
    diffs = [
        np.log1p(total / 25.0),
        np.log1p(np.abs(a[..., 2]) / 25.0),
        np.log1p(dist(a[..., :2]) / 25.0),
        direction,
        angle1,
        angle2,
        np.log1p(p),
        np.log1p(np.maximum(0, p - flat) * 3.0),
        np.log1p(ed),
        np.log1p(f),
        np.log1p(np.maximum(0, f - f.min(axis=-1, keepdims=True))),
        np.log1p(np.abs(d).mean(axis=-1)),
        np.log1p(np.abs(d).std(axis=-1)),
        np.log1p(dist(d[..., : min(12, d.shape[-1])])),
        np.log1p(dist(d[..., -4:])),
        p * 0.0 + float(fwd),
    ]
    return np.stack(diffs, -1).astype("f")


def local(bank, scene, kind, full=False):
    a = radio(bank["radio"], kind)
    b = radio(scene["radio"], kind)
    n, m = b.shape[:2]
    memory = vector(bank)
    query = vector(scene)
    out = []
    pred = {}
    for j in range(m):
        d, idx = cKDTree(a[:, j]).query(b[:, j], k=64 if full else K, workers=1)
        if full:
            dp = dist(scene["pos"][:, :, None] - bank["pos"][idx, j][:, None])
            da = dist(scene["axis"][:, :, None] - bank["axis"][idx, j][:, None])
            gather = {}
            gather["nearest"] = -dp[:, :, 0]
            for t in (4, 16, 64):
                score = -(d[:, None, :t] - d[:, None, :1]) / 0.37 - 2 * np.log1p(
                    (dp[:, :, :t] / 75.0) ** 2
                )
                gather["space" + str(t)] = logsumexp(score, axis=-1)
                gather["oriented" + str(t)] = logsumexp(
                    score - np.log1p((da[:, :, :t] / 0.63) ** 2), axis=-1
                )
            gather["position"] = bank["pos"][idx[:, 0], j]
            gather["median"] = np.median(bank["pos"][idx[:, :5], j], axis=1)
            gather["gap"] = d[:, 0]
            for k, v in gather.items():
                pred.setdefault(k, []).append(v)
        ii = np.broadcast_to(idx[:, None, :K], (n, m, K))
        _, jj = cKDTree(memory[:, j]).query(query.reshape(-1, 9), k=K, workers=1)
        uv = []
        for t, ix in enumerate((ii, jj.reshape(n, m, K))):
            pos = scene["pos"][:, :, None] - bank["pos"][ix, j]
            v = scene["axis"][:, :, None] - bank["axis"][ix, j]
            z = b[:, j, None, None, :] - a[ix, j]
            q = query[:, :, None] - memory[ix, j]
            uv.append(evidence(pos, v, z, q, t == 0))
        out.append(np.stack(uv, 2))
    design = np.stack(out, 1)
    assert design.shape == (n, m, m, 2, K, 16) and np.isfinite(design).all()
    return design, {name: np.stack(t, 1) for name, t in pred.items()}


def training(bank, kind, folds=6):
    groups = np.array(
        [int(sha(("near|" + s).encode())[:8], 16) % folds for s in bank["file"]]
    )
    out = None
    for fold in sorted(set(groups)):
        q = np.flatnonzero(groups == fold)
        b = np.flatnonzero(groups != fold)
        assert not set(bank["file"][q]) & set(bank["file"][b])
        z, _ = local(part(bank, b), part(bank, q), kind)
        if out is None:
            out = np.empty((len(groups),) + z.shape[1:], dtype="f")
        out[q] = z
    return out


def block(bank, test, kind, full=False):
    zs = []
    data = {}
    for i in range(0, len(test["file"]), 384):
        z, d = local(bank, part(test, slice(i, i + 384)), kind, full)
        zs.append(z)
        for k, r in d.items():
            data.setdefault(k, []).append(r)
    return np.concatenate(zs), {k: np.concatenate(r) for k, r in data.items()}
