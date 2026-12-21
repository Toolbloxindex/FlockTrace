"""Train the matched fingerprint models and verify their exported weights."""

from locate import (
    HERE,
    PROJECT,
    bank,
    digest,
    landmarks,
    fit,
    unpack,
    predict,
    metrics,
    sha,
    read,
    save,
    meter,
    torch,
    nn,
    Engine,
    KINDS,
    WIDTH,
    NODES,
)
from ordinary import get, MANIFEST
import argparse, sys
import numpy as np
from pathlib import Path

GROUPS = [1, 2, 5]
STEPS = 3200
SEEDS = [18347, 520779]
FILES = [
    "meter.py",
    "stream/ordinary.py",
    "stream/main.json",
    "radio/antenna.py",
    "radio/lookup.py",
    "where/locate.py",
    "where/train.py",
]
LOCK = HERE / "inputs.json"
DEST = HERE / "models"


def sources():
    return {f: sha((PROJECT / f).read_bytes()) for f in FILES}


def key(k, kind, seed):
    return f"g{k}-{kind}-{seed}.npz"


def inputs(k):
    a = bank(k)
    nodes = landmarks(a["pos"])
    return (
        a,
        nodes,
        dict(
            frames=len(a["rf"]),
            tags=a["rf"].shape[1],
            clips=len(a["length"]),
            recordings=len(set(a["sources"])),
            source=digest(a),
            points=sha(nodes.tobytes()),
        ),
    )


def manifest():
    return dict(
        sources=sources(),
        training={str(k): inputs(k)[2] for k in GROUPS},
        steps=STEPS,
        seeds=SEEDS,
        kind=KINDS,
    )


def fetch_metadata():
    assert (
        MANIFEST["source"] == "https://huggingface.co/datasets/songbirdini/v33da"
        and MANIFEST["revision"] == "d8c4d256864474d1d58810c25ac9c9c4b01d8db2"
    )
    total = 0
    for i, r in enumerate(MANIFEST["files"]):
        assert r["name"] == f"v33da-{i:05d}.parquet"
        total += r["size"]
        assert total <= 212810297
        get(r)
        if i % 5 == 0:
            print("CP", 999, "C", i, flush=True)
    assert total == 212810297
    return total


def calibration(model, a, nodes, kind, device):
    ids = np.arange(0, len(a["rf"]), 11)
    y = predict([model], nodes, a["rf"][ids], kind, device)["estimate"]
    t = metrics(y, a["pos"][ids])
    return dict(
        median=t["median"], p90=t["p90"], mean=t["mean"], n=t["count"], within=t["hits"]
    )


def learn_family(out, device, fetch, stamp, deadline):
    out.mkdir(exist_ok=True, parents=True)
    assert not list(out.iterdir())
    meter.prepare(SEEDS[0])
    monitor = meter.Meter(deadline, device)
    size = fetch_metadata() if fetch else 0
    info = dict(
        calibration={},
        loaded=size,
        source=sources(),
        models={},
        hardware=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        python=sys.version.split()[0],
        numpy=str(np.__version__),
        torch=str(torch.__version__),
    )
    for k in GROUPS:
        a, nodes, mark = inputs(k)
        assert mark == stamp[str(k)]
        info["calibration"][str(k)] = mark
        for kind in KINDS:
            for seed in SEEDS:
                name = key(k, kind, seed)
                weights, r = fit(a, nodes, kind, device, seed, STEPS, monitor)
                path = out / name
                with path.open("xb") as f:
                    np.savez_compressed(f, **weights)
                assert path.stat().st_size <= 650000
                with np.load(path, allow_pickle=False) as g:
                    model = unpack(g, device)
                report = calibration(model, a, nodes, kind, device)
                r.update(sha256=sha(path.read_bytes()), group=k, sanity=report)
                info["models"][name] = r
                del weights, model
        del a, nodes
    t = monitor.step("done")
    info.update(
        seconds=t["wall"],
        temperature=max(p["temperature"] for p in monitor.points),
        memory=max(p["reserved"] for p in monitor.points),
    )
    assert sources() == info["source"] and len(info["models"]) == len(GROUPS) * len(
        KINDS
    ) * len(SEEDS)
    p = out / "summary.json"
    save(p, info)
    print(
        "Training complete", sha(p.read_bytes()), round(info["seconds"], 3), flush=True
    )


def load(k, kind, device="cpu", dest=DEST, seeds=None):
    if seeds is None:
        seeds = SEEDS
    meta = read(dest / "summary.json")
    assert meta["source"] == sources() and meta["calibration"] == read(LOCK)["training"]
    models = []
    for seed in seeds:
        name = key(k, kind, seed)
        r = meta["models"][name]
        assert [r["seed"], r["kind"], r["group"], r["steps"]] == [seed, kind, k, STEPS]
        p = dest / name
        assert r["sha256"] == sha(p.read_bytes())
        with np.load(p, allow_pickle=False) as f:
            models.append(unpack(f, device))
    return models


def verify(dest):
    meta = read(dest / "summary.json")
    assert read(LOCK) == manifest()
    for k in GROUPS:
        a, nodes, mark = inputs(k)
        for kind in KINDS:
            models = load(k, kind, "cpu", dest)
            for net, seed in zip(models, SEEDS):
                name = key(k, kind, seed)
                expected = meta["models"][name]["sanity"]
                q = calibration(net, a, nodes, kind, "cpu")
                print(name, q, flush=True)
                assert (
                    q["n"] == expected["n"]
                    and abs(q["within"] - expected["within"]) <= 1
                )
                assert all(
                    abs(q[m] - expected[m]) < 0.10 for m in ["median", "p90", "mean"]
                )
    print("All checks passed", sha((dest / "summary.json").read_bytes()))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("action", choices=["lock", "train", "verify"])
    a.add_argument("--fetch", action="store_true")
    a.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a.add_argument("--out", type=Path)
    opt = a.parse_args()
    if opt.action == "lock":
        spec = manifest()
        if not LOCK.exists():
            save(LOCK, spec)
        assert spec == read(LOCK)
        print(sha(LOCK.read_bytes()), sum(p.numel() for p in Engine().parameters()))
    elif opt.action == "train":
        learn_family(
            opt.out or PROJECT / "cache" / "location-refit",
            opt.device,
            opt.fetch,
            read(LOCK)["training"],
            2200 if opt.device == "cuda" else 36000,
        )
    else:
        if opt.fetch:
            fetch_metadata()
        verify(opt.out or DEST)
