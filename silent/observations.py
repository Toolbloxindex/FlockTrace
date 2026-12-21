"""Materialize image, position and development-only labels for silent matching."""

import numpy as np
from media import HERE, BASE_FOLDER, blocks, digest, keys, read, control


def table(part, folder=BASE_FOLDER, limit=None):
    records = []
    rows = []
    data = list(blocks(part))
    meta = HERE / (part + ".inputs.json")
    seals = read(meta)["objects"] if meta.exists() else {}
    for name, p in data if limit is None else data[:limit]:
        with np.load(folder / name, allow_pickle=False) as f:
            q = {k: f[k] for k in f.files}
        control(q, p)
        if seals:
            assert digest(q) == seals[name]["content"]
        rows.extend(p)
        records.append(q)
    t = {k: np.concatenate([r[k] for r in records]) for k in records[0]}
    t["files"] = np.array([r["stem"] for r in rows])
    t["days"] = np.array([r["day"] for r in rows])
    assert np.array_equal(t["files"][::2], t["files"][1::2])
    return t


def targets(data, part):
    assert part in ("train", "tune")
    from selection import labels

    v = labels()[2][data["row"]]
    assert np.all(v[::2] != v[1::2])
    assert np.array_equal(
        data["row"], [r["row"] for p in keys(part) for r in p][: len(v)]
    )
    return v


def oriented(v, y):
    idx = np.arange(len(y))
    return v[idx, y] - v[idx, y[idx ^ 1]]


def effect(v, y):
    return oriented(v, y).reshape(-1, 2).sum(1)


def rate(d):
    return float((np.sign(d).mean() + 1) / 2)


def split(v, rows):
    return {k: t[rows] for k, t in v.items()}
