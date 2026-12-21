"""Evaluate the selective visual reference without using any radio measurements."""

import argparse
import numpy as np
from camera import images, rows, HERE, PROJECT, sha, read, save
from reader import forecast, decouple
from validate_camera import freeze
from patches import solve, train, read_patches, qualify
from frames import poses

OUT = HERE / "visual"
FROZEN = HERE / "agreement.sources.json"
PRED = OUT / "agreement.pred.npz"
DAYS = {
    "pilot": ["2021-08-04", "2021-08-05"],
    "confirm": ["2021-08-06", "2021-08-07", "2021-08-08"],
}


def seal():
    src = freeze()
    for name in ["patches.py", "agreement.py"]:
        src["continuous/" + name] = sha((HERE / name).read_bytes())
    for name, meta in read(HERE / "detector/training.json")["models"].items():
        src["continuous/detector/" + name + ".npz"] = meta["sha256"]
    return src


def select(part):
    records = rows("held")
    idx = np.array([i for i, r in enumerate(records) if r["day"] in DAYS[part]])
    assert len(idx) == 42 * len(DAYS[part])
    obs = [records[i] for i in idx]
    return idx, obs


def predict(device):
    d = forecast("held", device=device)
    q = read_patches(images("held"), d, train())
    return {**d, **q, "admitted": qualify(d, q)}


def references(obs):
    by = poses([r["name"] for r in obs])
    y = np.stack([by[r["name"]][0][r["n"] // 2, :, 2] for r in obs])
    assert y.shape == (len(obs), 4, 2) and np.isfinite(y).all()
    return y


def counts(z, truth, ok):
    d = np.linalg.norm(z - truth, axis=-1)

    def group(delta):
        if not len(delta):
            return {}
        good = delta <= 28.0
        return dict(
            n=len(delta),
            scenes=int(good.all(1).sum()),
            tags=int(good.sum()),
            hits=good.sum(0).tolist(),
            median=float(np.median(delta)),
            p90=float(np.quantile(delta, 0.9)),
            worst=float(np.max(delta)),
        )

    return {"all": group(d), "admitted": group(d[ok])}


def score(part, obs, p, ref):
    days = np.array([v["day"] for v in obs])
    files = np.array([v["stem"] for v in obs])
    eligible = qualify(p, p)
    assert np.array_equal(eligible, p["admitted"])
    n = len(p["color"])
    rolled = np.arange(n)
    for day in DAYS[part]:
        j = np.flatnonzero(days == day)
        rolled[j] = np.roll(j, len(j) // 2)
    anon = decouple(p)
    grayorder, _ = solve(anon["luma_gray"])
    loc = anon["gray"]
    best = np.take_along_axis(loc, p["order"][:, :, None], axis=1)
    assert np.array_equal(best, p["proposed"])
    assert np.array_equal(solve(np.log(1.0e-6 + p["patch"]))[0], p["order"])
    systems = {
        "proposal": best,
        "color": p["color"],
        "luma": p["shade"],
        "luma_assign": np.take_along_axis(loc, grayorder[:, :, None], axis=1),
        "wrong_names": np.roll(best, 1, axis=1),
        "wrong_time": best[rolled],
    }
    result = {name: counts(z, ref, eligible) for name, z in systems.items()}
    filesused = len(set(files[eligible]))
    take = int(eligible.sum())
    q = result["proposal"]["admitted"]
    gates = dict(
        coverage=take >= 0.45 * n,
        sources=filesused >= 30,
        exact=bool(take and q["scenes"] >= 0.97 * take),
        tags=bool(take and q["tags"] >= 0.985 * 4 * take),
        controls=bool(
            take
            and all(
                result[name]["admitted"]["scenes"] <= 0.10 * take
                for name in ["wrong_names", "wrong_time"]
            )
        ),
    )
    daily = {
        day: counts(best[days == day], ref[days == day], eligible[days == day])
        for day in DAYS[part]
    }
    return dict(
        n=n,
        admitted=take,
        files=len(set(files)),
        admitted_files=filesused,
        gates=gates,
        valid=all(gates.values()),
        daily=daily,
        result=result,
        missed_admitted=np.flatnonzero(
            eligible & (np.linalg.norm(best - ref, axis=-1) > 28.0).any(1)
        ).tolist(),
    )


def run(action, part, device):
    if action == "seal":
        if not FROZEN.exists():
            save(FROZEN, seal())
        assert read(FROZEN) == seal()
        print(sha(FROZEN.read_bytes()))
        return
    assert seal() == read(FROZEN)
    phase = read(HERE / ("agreement-" + part + ".lock.json"))["snapshot"]
    assert sha(FROZEN.read_bytes()) in phase["command"]
    if action in ("record", "check"):
        fresh = predict(device)
        if action == "record":
            assert part == "pilot"
            with PRED.open("xb") as f:
                np.savez_compressed(f, **fresh)
        with np.load(PRED, allow_pickle=False) as ff:
            for k, v in fresh.items():
                assert np.allclose(v, ff[k], atol=0.002, rtol=1.0e-6), k
        print(len(fresh["proposed"]), sha(PRED.read_bytes()))
        if action == "record":
            return
    if part == "confirm":
        assert sha(PRED.read_bytes()) in phase["command"]
    ix, obs = select(part)
    truth = OUT / ("agreement." + part + ".truth.npz")
    dest = OUT / ("agreement." + part + ".json")
    if action in ("open", "check"):
        y = references(obs)
        if action == "open":
            with truth.open("xb") as f:
                np.savez_compressed(f, ref=y)
        with np.load(truth, allow_pickle=False) as f:
            assert np.array_equal(f["ref"], y)
    with (
        np.load(PRED, allow_pickle=False) as ff,
        np.load(truth, allow_pickle=False) as gt,
    ):
        info = score(part, obs, {k: ff[k][ix] for k in ff}, gt["ref"])
    info.update(
        weights=sha(FROZEN.read_bytes()),
        forecast=sha(PRED.read_bytes()),
        reference=sha(truth.read_bytes()),
        images=sha((HERE / "held.images.json").read_bytes()),
    )
    if action == "open":
        save(dest, info)
    assert read(dest) == info
    print(
        info["valid"],
        info["gates"],
        info["n"],
        info["files"],
        info["admitted"],
        info["admitted_files"],
    )
    for k, res in info["result"].items():
        print(k, res["all"].get("scenes"), res["admitted"])


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("action", choices=["seal", "record", "check", "score", "open"])
    a.add_argument("part", choices=sorted(DAYS), default="pilot", nargs="?")
    a.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    o = a.parse_args()
    run(o.action, o.part, o.device)
