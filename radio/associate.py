"""Radio to track associations by changes in signal and 3D motion. No caller inputs."""

import argparse, itertools
import numpy as np
from scipy.stats import rankdata
from antenna import HERE, PROJECT, DATE, sha, read, save, cached, features

SPLITS = {"pilot": [(1, 1)], "confirm": [(2, 0), (5, 0)]}
LOCK = HERE / "association.json"


def source():
    return {
        f: sha((PROJECT / f).read_bytes())
        for f in [
            "stream/main.json",
            "radio/antenna.py",
            "radio/associate.py",
            "radio/PROTOCOL.md",
        ]
    }


def prepare(d):
    # Exclude every inter-event frame difference.
    lengths = d["length"]
    n = len(lengths)
    heads = lengths.cumsum() - lengths
    ok = np.ones(int(lengths.sum()) - 1, dtype=bool)
    ok[heads[1:] - 1] = False
    assert np.min(lengths) >= 4 and ok.sum() == lengths.sum() - len(lengths)
    indices = heads - np.arange(n)
    v = features(d["rf"])
    m = d["rf"].shape[1]
    out = {}
    for tag, a in {
        "joint": np.concatenate([v["phase"], v["power"] / 6.0], axis=2),
        "power": v["power"],
        "phase": v["phase"],
        "body": d["pose"][:, :, 2].astype(float),
    }.items():
        steps = np.linalg.norm(np.diff(a, axis=0), axis=-1)[ok]
        out[tag] = np.add.reduceat(steps, indices, axis=0) / (lengths - 1)[:, None]
        assert out[tag].shape == (n, m) and np.isfinite(out[tag]).all()
    return out


def scoremat(a, b):
    # Spearman with tied observations assigned their mean rank. Constant columns get zero.
    def unit(v):
        x = rankdata(v, axis=0)
        x -= x.mean(0)
        return x / np.maximum(np.linalg.norm(x, axis=0), 1e-12)

    return unit(a).T @ unit(b)


def match(z):
    m = len(z)
    a = np.stack(list(itertools.permutations(range(m))))
    v = z[np.arange(m), a].mean(1)
    w = np.argsort(-v, kind="stable")
    p = a[w[0]]
    margin = z[np.arange(m), p] - np.where(np.eye(m, dtype=bool)[p], -np.inf, z).max(1)
    return dict(
        order=p.tolist(),
        mean=float(v[w[0]]),
        runner=float(v[w[1]]),
        gap=float(v[w[0]] - v[w[1]]),
        minimum=float(z[np.arange(m), p].min()),
        weakest_row=float(margin.min()),
        matrix=z.round(7).tolist(),
    )


def split(files):
    # Balance the number of events across two recording-disjoint halves.
    stems, n = np.unique(files, return_counts=True)
    total = [0, 0]
    a = {}
    for j in sorted(range(len(stems)), key=lambda i: (-n[i], sha(stems[i].encode()))):
        q = int(total[1] < total[0])
        total[q] += int(n[j])
        a[stems[j]] = q
    return np.array([a[t] for t in files])


def details(x, files):
    b = x["body"]
    a = x["joint"]
    n = len(files)
    mask = split(files)
    halves = [match(scoremat(a[mask == j], b[mask == j])) for j in range(2)]
    overall = match(scoremat(a, b))
    marker = np.array(overall["order"])
    shifted = np.empty_like(a)
    for name in sorted(set(files)):
        ii = np.flatnonzero(files == name)
        shifted[ii] = np.roll(a[ii], len(ii) // 2, axis=0)
    z = scoremat(shifted, b)
    acc = float(z[np.arange(len(marker)), marker].mean())
    result = dict(
        joint=overall,
        halves=halves,
        power=match(scoremat(x["power"], b)),
        phase=match(scoremat(x["phase"], b)),
        shifted=match(z),
        collapsed=float(overall["mean"] - acc),
        shifted_at_original=acc,
        sizes=[int(sum(mask == j)) for j in range(2)],
        n=n,
        files=len(set(files)),
    )
    gates = dict(
        coverage=n >= 1000 and result["files"] >= 20 and min(result["sizes"]) >= 400,
        stable=all(h["order"] == overall["order"] for h in halves),
        positive=overall["mean"] >= 0.42 and overall["minimum"] >= 0.27,
        specific=overall["gap"] >= 0.075 and overall["weakest_row"] >= 0.12,
        timing=result["collapsed"] >= 0.25,
    )
    return {**result, "gates": gates, "pass": all(gates.values())}


def fixture():
    rng = np.random.default_rng(746)
    p = rng.standard_normal((2000, 4))
    a = p[:, [0, 1, 3, 2]]
    q = details(
        {"joint": a, "power": a, "phase": a, "body": p},
        np.repeat(np.arange(100).astype(str), 20),
    )
    assert q["pass"] and q["joint"]["order"] == [0, 1, 3, 2]
    assert not match(scoremat(a, np.ones_like(p)))["gap"]


def audit(k, j, stage):
    day = DATE[k][j]
    f = HERE / (day + ".json")
    note = HERE / (day + ".npz")
    if stage != "score":
        d = cached(day)
        r = prepare(d)
        r["files"] = d["recording"]
        r["path"] = d["path"]
        if stage == "record":
            with note.open("xb") as g:
                np.savez_compressed(g, **r)
        v = np.load(note, allow_pickle=False)
        for tag, w in r.items():
            if w.dtype.kind == "f":
                assert np.allclose(v[tag], w, rtol=1.0e-10, atol=1.0e-10)
            else:
                assert np.array_equal(v[tag], w)
    q = np.load(note, allow_pickle=False)
    z = details(q, q["files"])
    output = dict(sha=sha(note.read_bytes()), group=k, date=day, **z)
    if stage == "record":
        save(f, output)
    assert read(f) == output
    print(
        day,
        z["joint"],
        z["collapsed"],
        z["gates"],
        z["pass"],
        sha(f.read_bytes()),
        flush=True,
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage", choices=["freeze", "record", "check", "score"])
    a.add_argument("part", choices=["pilot", "confirm"], nargs="?", default="pilot")
    args = a.parse_args()
    fixture()
    if args.stage == "freeze":
        save(LOCK, source())
        print(sha(LOCK.read_bytes()))
    else:
        assert (
            read(LOCK) == source()
            and sha(LOCK.read_bytes())
            in read(HERE / (args.part + ".lock.json"))["snapshot"]["command"]
        )
        for k, t in SPLITS[args.part]:
            audit(k, t, args.stage)
