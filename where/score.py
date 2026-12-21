"""Score immutable position forecasts against the separately extracted camera tracks."""

import argparse
from infer import (
    CASES,
    OUTPUT,
    HERE,
    path,
    getset,
    verify,
    METHODS,
    CONVENTIONAL,
    unpacked,
    pathname,
    np,
    read,
    sha,
    save,
    files,
)
from samples import assemble
from scipy.spatial import cKDTree

RESAMPLES = 20_000


def summary(d):
    return dict(
        n=int(d.size),
        hits=int((d <= 50.0).sum()),
        broad=int((d <= 100.0).sum()),
        large=int((d > 250).sum()),
        success=float((d <= 50.0).mean()),
        median=float(np.median(d)),
        mean=float(np.mean(d)),
        p90=float(np.quantile(d, 0.90)),
        p95=float(np.quantile(d, 0.95)),
    )


def interval(x):
    return np.quantile(x, [0.025, 0.975]).tolist()


def resample(errors, g, seed):
    names = ["joint"] + CONVENTIONAL
    us, idx = np.unique(g, return_inverse=True)
    total = np.bincount(idx) * errors["joint"].shape[1]
    z = np.stack(
        [np.bincount(idx, weights=(errors[k] <= 50).sum(1)) for k in names], axis=1
    )
    rates = z.sum(0) / total.sum()
    best = rates[1:].argmax() + 1
    per = z / total[:, None]
    avg = per.mean(0)
    rng = np.random.default_rng(seed)
    samples = []
    balanced = []
    for j in range(0, RESAMPLES, 500):
        h = rng.multinomial(len(us), np.full(len(us), 1.0 / len(us)), size=500)
        u = (h @ z) / (h @ total)[:, None]
        samples.append(u[:, 0] - u[:, 1:].max(1))
        v = h @ per / len(us)
        balanced.append(v[:, 0] - v[:, 1:].max(1))
    return dict(
        best=names[best],
        accuracy=float(rates[best]),
        gain=float(rates[0] - rates[best]),
        interval=interval(np.concatenate(samples)),
        equal_gain=float(avg[0] - avg[1:].max()),
        equal_interval=interval(np.concatenate(balanced)),
        equal_best=names[avg[1:].argmax() + 1],
    )


def subgroup(d, g, mask):
    return (
        dict(
            files=int(len(set(np.broadcast_to(g[:, None], mask.shape)[mask]))),
            **summary(d[mask]),
        )
        if mask.any()
        else None
    )


def review(k, h, bank, raw, ref, preds, confidence):
    assert set(preds) == set(METHODS)
    assert all(np.array_equal(raw[key], ref[key]) for key in ("key", "group", "date"))
    p = ref["value"].astype(float)
    g = ref["group"]
    days = ref["date"]
    assert np.isfinite(p).all()
    errors = {
        name: np.linalg.norm(x.astype(float) - p, axis=-1) for name, x in preds.items()
    }
    detailed = {key: summary(v) for key, v in errors.items()}
    primary = errors["joint"]
    files = int(len(set(g)))
    ci = resample(errors, g, 422633 + k + 100 * h)
    movement = np.stack(
        [
            cKDTree(bank[:, j]).query(p[:, j], k=1, workers=1)[0]
            for j in range(p.shape[1])
        ],
        axis=1,
    )
    perches = {
        name: subgroup(primary, g, mask)
        for name, mask in [
            ("near", movement <= 20),
            ("far", movement > 20),
            ("distant", movement > 50),
        ]
    }
    bydate = {
        day: {
            name: summary(errors[name][days == day])
            for name in ["joint", ci["best"], "power", "phase", "rolled"]
        }
        for day in sorted(set(days.tolist()))
    }
    bytag = {str(i): summary(primary[:, i]) for i in range(p.shape[1])}
    rank = np.argsort(-confidence.ravel(), kind="stable")
    coverage = {}
    for pct in [10, 25, 50, 75, 90]:
        m = np.zeros(primary.size, bool)
        m[rank[: int(len(m) * pct / 100)]] = True
        m = m.reshape(primary.shape)
        coverage[str(pct)] = dict(
            least_mass=float(confidence[m].min()),
            model=subgroup(primary, g, m),
            baseline=subgroup(errors[ci["best"]], g, m),
        )
    level = detailed["joint"]["success"]
    gates = dict(
        accuracy=level >= 0.55,
        gain=ci["gain"] >= 0.03,
        paired=ci["interval"][0] > 0.0,
        sync=level
        - max(detailed[t]["success"] for t in ["switched", "rolled", "median_device"])
        >= 0.10,
        files=files >= 60,
        daily=all(
            day["joint"]["success"] > day[ci["best"]]["success"]
            for day in bydate.values()
        ),
    )
    return dict(
        group=k,
        overlap=h,
        n=len(g),
        files=files,
        detail=detailed,
        contrast=ci,
        criteria=gates,
        pass_main=bool(not h and all(gates.values())),
        dates=bydate,
        devices=bytag,
        coverage=coverage,
        by_training_distance=perches,
    )


def run(action, part):
    receipt = OUTPUT / "sealed.json"
    verify(read(receipt))
    digest = sha(receipt.read_bytes())
    if part == "confirm":
        assert digest in read(HERE / "confirm.lock.json")["snapshot"]["command"]
    for k in CASES[part]:
        if action in ("open", "check"):
            assemble(k, action == "open", truth=True)
        a, nodes, x, dates, n = getset(k)
        both = {**unpacked(path(k, "classical")), **unpacked(path(k, "network"))}
        mass = both.pop("confidence")
        for h, idx in [(False, slice(0, n)), (True, slice(n, None))]:
            ref = pathname(k, h, "pose")
            raw = pathname(k, h, "signal")
            result = review(
                k,
                h,
                a["pos"],
                unpacked(raw),
                unpacked(ref),
                {key: v[idx] for key, v in both.items()},
                mass[idx],
            )
            result.update(seal=digest, reference=sha(ref.read_bytes()))
            dest = HERE / ("overlap" if h else "ordinary")
            dest = dest.with_name(dest.name + f"-{k}.json")
            if action == "open":
                save(dest, result)
            assert result == read(dest)
            print(
                k,
                h,
                result["pass_main"],
                result["criteria"],
                result["detail"]["joint"],
                result["contrast"],
                flush=True,
            )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("action", choices=["open", "score", "check"])
    a.add_argument("part", choices=sorted(CASES))
    opt = a.parse_args()
    run(opt.action, opt.part)
