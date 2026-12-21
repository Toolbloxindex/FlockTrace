"""Second implementation. Plain NumPy from raw phase angles to independent hit counts."""

import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from pathlib import Path
import json, hashlib, argparse

ROOT = Path(__file__).resolve().parents[1]
LOC = ROOT / "where"


def load(p):
    with np.load(p, allow_pickle=False) as f:
        return dict(f)


def read(p):
    return json.loads(p.read_bytes())


def make_features(r, mode):
    # Work directly with angle differences rather than complex phasors.
    i, j = np.triu_indices(4, 1)
    theta = np.pi * (r[..., i].astype("d") - r[..., j]) / 180.0
    vector = np.concatenate(
        [
            np.cos(theta),
            np.sin(theta),
            np.clip((r[..., 4:].astype("d") + 56.0) / 6.0, -5.0, 5.0),
        ],
        -1,
    )
    if mode == "power":
        vector[..., :12] = 0.0
    if mode == "phase":
        vector[..., 12:] = 0.0
    tag = np.eye(4)[np.arange(r.shape[1])]
    z = np.concatenate((vector, np.tile(tag, (len(r), 1, 1))), -1)
    return z.reshape(-1, 20)


def network(z, wt):
    def layer(x, i):
        return x @ wt["layers." + i + ".weight"].T + wt["layers." + i + ".bias"]

    def norm(x, i):
        t = x - np.mean(x, axis=1, keepdims=True)
        s = t / np.sqrt(1.0e-5 + np.mean(t * t, axis=1, keepdims=True))
        return s * wt["layers." + i + ".weight"] + wt["layers." + i + ".bias"]

    y = layer(z, "0")
    for n in ("1", "2", "3", "4"):
        a = layer(norm(y, n + ".norm"), n + ".stream.0")
        y += layer(a / (1.0 + np.exp(-a)), n + ".stream.3")
    out = layer(norm(y, "5"), "6")
    odds = np.exp(out - np.max(out, axis=1, keepdims=True))
    return odds / np.sum(odds, axis=1, keepdims=True)


def forward(group, mode, r, nodes):
    x = make_features(r, mode)
    kernel = np.exp(
        -(np.linalg.norm(nodes[:, None] - nodes[None, :], axis=2) ** 2) / 2048.0
    )
    wts = []
    for seed in [18347, 520779]:
        f = LOC / "models" / f"g{group}-{mode}-{seed}.npz"
        wts.append({k: v.astype("d") for k, v in load(f).items()})
    out = []
    for j in range(0, len(x), 768):
        a, b = [network(x[j : j + 768], wt) for wt in wts]
        mix = 0.5 * (a + b)
        vote = mix @ kernel
        q = np.argmax(vote, axis=1)
        w = mix * kernel[q]
        xyz = (w @ nodes) / w.sum(-1, keepdims=True)
        out.append(xyz)
    return np.concatenate(out).reshape(len(r), r.shape[1], 3)


def check(group):
    bank = load(LOC / "records" / f"learn-{group}.npz")
    preds = load(LOC / "predictions" / f"g{group}-network.npz")
    other = load(LOC / "predictions" / f"g{group}-classical.npz")
    result = {}
    offset = 0
    for dataset in ("ordinary", "overlap"):
        p = LOC / "records" / (dataset + "-" + str(group))
        r = load(Path(str(p) + ".signal.npz"))["value"]
        y = load(Path(str(p) + ".pose.npz"))["value"].astype("d")
        info = read(LOC / (dataset + "-" + str(group) + ".json"))
        ix = slice(offset, offset + len(r))
        count = {}
        diff = {}
        for name, value in {**preds, **other}.items():
            if name == "confidence":
                continue
            val = value[ix].astype("d")
            d = np.linalg.norm(y - val, axis=2)
            ref = info["detail"][name]
            assert d.size == ref["n"]
            assert int((d <= 50.0).sum()) == ref["hits"]
            assert int((d <= 100.0).sum()) == ref["broad"]
            assert int((d > 250.0).sum()) == ref["large"]
            assert abs(float(np.median(d)) - ref["median"]) < 1.0e-8
            count[name] = int((d <= 50.0).sum())
            if name in ["joint", "power", "phase"]:
                z = forward(
                    group,
                    "both" if name == "joint" else name,
                    r,
                    bank["nodes"].astype("d"),
                )
                error = np.linalg.norm(z - y, axis=2)
                drift = np.linalg.norm(z - val, axis=2)
                diff[name] = dict(
                    maximum_mm=float(drift.max()),
                    over_one_mm=int((drift > 1.0).sum()),
                    hit_changes=int(((error <= 50.0) != (d <= 50.0)).sum()),
                )
        result[dataset] = dict(
            transmitters=int(y.size // 3), recomputed_50mm=count, neural=diff
        )
        print(group, dataset, result[dataset]["transmitters"], diff, flush=True)
        offset += len(r)
    assert offset == len(preds["joint"])
    return result


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--record", action="store_true")
    opt = a.parse_args()
    base = read(LOC / "predictions" / "sealed.json")
    for name, digest in base.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
    r = {str(k): check(k) for k in (1, 2, 5)}
    where = Path(__file__).with_name("audit.json")
    if opt.record:
        with where.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(r, f, sort_keys=True, indent=2)
            f.write("\n")
    prior = read(where)
    for k in r:
        for ds, block in r[k].items():
            recorded = prior[k][ds]
            assert block["recomputed_50mm"] == recorded["recomputed_50mm"]
            for name, m in block["neural"].items():
                other = recorded["neural"][name]
                assert m["hit_changes"] == other["hit_changes"]
                assert m["over_one_mm"] == other["over_one_mm"]
                assert abs(m["maximum_mm"] - other["maximum_mm"]) < 0.01
    print(
        "All location summaries match. Inspect independent inference drift in audit.json."
    )


if __name__ == "__main__":
    main()
