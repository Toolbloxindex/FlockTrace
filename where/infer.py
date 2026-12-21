"""Cross-date, radio-only prediction. No visual references at test time."""

import argparse
from samples import (
    HERE,
    PROJECT,
    CASES,
    ORDER,
    BASE,
    train_path,
    expand,
    unpacked,
    put,
    pathname,
    np,
    read,
    sha,
    save,
)
from conventional import run, CONVENTIONAL
from locate import predict, KINDS, torch, meter
from train import load, DEST, LOCK, SEEDS, FILES

FROZEN = HERE / "comparison.json"
OUTPUT = HERE / "predictions"
METHODS = CONVENTIONAL + [
    "median_device",
    "joint",
    "power",
    "phase",
    "seedA",
    "seedB",
    "switched",
    "rolled",
]


def files(paths):
    return {p.relative_to(PROJECT).as_posix(): sha(p.read_bytes()) for p in paths}


def verify(spec):
    for k, d in spec.items():
        assert sha((PROJECT / k).read_bytes()) == d, k


def frozen():
    paths = [PROJECT / f for f in FILES] + [LOCK, HERE / "fit.lock.json"]
    paths.extend(
        HERE / name
        for name in [
            "samples.py",
            "conventional.py",
            "infer.py",
            "score.py",
            "PROTOCOL.md",
        ]
    )
    for k in ORDER:
        paths.append(train_path(k))
        for overlap in (False, True):
            paths.append(pathname(k, overlap, "signal"))
    return files(paths)


def getset(k):
    vals = unpacked(train_path(k))
    a = dict(rf=expand(vals["eight"]), pos=vals["pos"])
    data = [unpacked(pathname(k, h, "signal")) for h in (False, True)]
    labels = np.concatenate([t["date"] for t in data])
    x = expand(np.concatenate([t["value"] for t in data]))
    assert np.isfinite(x).all()
    return a, vals["nodes"], x, labels, len(data[0]["key"])


def compute(k, which):
    a, nodes, x, dates, n = getset(k)
    if which == "classical":
        return run(a, x)
    result = {}
    for kind in KINDS:
        systems = load(k, kind)
        estimates = predict(systems, nodes, x, kind)
        result["joint" if kind == "both" else kind] = estimates["estimate"]
        if kind != "both":
            continue
        result["confidence"] = estimates["mass"]
        for net, key in zip(systems, ["seedA", "seedB"]):
            result[key] = predict([net], nodes, x, kind)["estimate"]
        result["switched"] = predict(systems, nodes, np.roll(x, 1, axis=1), kind)[
            "estimate"
        ]
        index = np.arange(len(x))
        for block in (index[:n].copy(), index[n:].copy()):
            for day in np.unique(dates[block]):
                ix = block[dates[block] == day]
                index[ix] = np.roll(ix, len(ix) // 2)
        result["rolled"] = result["joint"][index]
    return result


def path(k, which):
    return OUTPUT / f"g{k}-{which}.npz"


def snapshot():
    return files(
        [FROZEN, HERE / "pilot.lock.json", DEST / "summary.json"]
        + sorted(DEST.glob("*.npz"))
        + [path(k, name) for k in ORDER for name in ["classical", "network"]]
    )


def execute(action, kind="all", group=0):
    if action == "freeze":
        if not FROZEN.exists():
            save(FROZEN, frozen())
        assert read(FROZEN) == frozen()
        print(sha(FROZEN.read_bytes()))
        return
    verify(read(FROZEN))
    plan = read(HERE / "pilot.lock.json")["snapshot"]
    assert sha(FROZEN.read_bytes()) in plan["command"]
    if action == "seal":
        manifest = OUTPUT / "sealed.json"
        if not manifest.exists():
            save(manifest, snapshot())
        verify(read(manifest))
        print(sha(manifest.read_bytes()))
        return
    if action == "replay":
        verify(read(OUTPUT / "sealed.json"))
    meter.prepare()
    for k in ORDER:
        if group and group != k:
            continue
        for which in ["classical", "network"]:
            if kind not in ["all", which]:
                continue
            f = path(k, which)
            pred = compute(k, which)
            if action == "record":
                put(f, pred)
            saved = unpacked(f)
            assert set(pred) == set(saved)
            for name, v in pred.items():
                assert np.isfinite(v).all()
                delta = np.abs(saved[name] - v)
                assert delta.max() <= (1.0e-5 if name == "confidence" else 0.005), (
                    name,
                    delta.max(),
                )
            print(
                f.name,
                len(pred),
                len(next(iter(pred.values()))),
                sha(f.read_bytes()),
                flush=True,
            )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("action", choices=["freeze", "record", "seal", "replay"])
    a.add_argument("--group", choices=[0, 1, 2, 5], type=int, default=0)
    a.add_argument("--kind", choices=["classical", "network", "all"], default="all")
    o = a.parse_args()
    execute(o.action, o.kind, o.group)
