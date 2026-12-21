"""Verify the frozen forecasts first, then compare them with visual track order."""

from pathlib import Path
import numpy as np
import argparse, math
from antenna import HERE, DATE, sha, read, save, cached
from lookup import ORDER, dist
from present import FOLDS
import associate
from threadpoolctl import threadpool_limits

LOC = HERE / "forecasts"
OUT = HERE / "reference"
COPIES = 20000
CLOSE = 100.0


def seal(part, folder):
    def names():
        yield "day-" + DATE[1][0] + ".npz"
        for k, days in FOLDS[part].items():
            if k != 1:
                yield "day-" + DATE[k][0] + ".npz"
            for day in days:
                yield "day-" + day + ".npz"
                yield "guess-" + day + ".npz"

    return {f: sha((folder / f).read_bytes()) for f in names()}


def build_ref(k, day, p):
    d = cached(day)
    i = np.cumsum(d["length"]) - d["length"] + d["length"] // 2
    true = d["pose"][i][:, ORDER[k], 2].astype(float)
    expected = dist(true[:, :, None] - p["pos"][:, None, :])
    assert np.all((expected == 0).sum(axis=2) == 1)
    ids = expected.argmin(2)
    assert np.all(np.sort(ids, axis=1) == np.arange(len(ORDER[k])))
    assert np.array_equal(d["recording"], p["recording"]) and np.array_equal(
        d["rf"][i], p["radio"]
    )
    corr = associate.details(associate.prepare(d), d["recording"])
    return dict(
        order=ids.astype("i1"),
        joint=np.array(corr["joint"]["order"], dtype="i1"),
        correlations=np.array(corr["joint"]["matrix"]),
        counts=d["length"].astype("i2"),
        rail=np.abs(d["rf"][i, :, 0]) >= 749999.5,
    )


def grade_day(k, day, folder, out, mode):
    with np.load(folder / ("day-" + day + ".npz"), allow_pickle=False) as data:
        p = dict(data)
    with np.load(folder / ("guess-" + day + ".npz"), allow_pickle=False) as z:
        q = dict(z)
    path = out / ("reference-" + day + ".npz")
    if mode != "score":
        fresh = build_ref(k, day, p)
        if mode == "record":
            with path.open("xb") as f:
                np.savez_compressed(f, **fresh)
    with np.load(path, allow_pickle=False) as t:
        r = dict(t)
    if mode != "score":
        assert all(np.array_equal(v, r[name]) for name, v in fresh.items())
    n, m = r["order"].shape
    right = q["assignment"] == r["order"][:, None, :]
    j = q["method"].tolist()
    exact = right.all(2)
    main = j.index("joint")
    target = np.take_along_axis(p["pos"], r["order"][:, :, None], axis=1)
    e = {
        label: dist(q[label] - target)
        for label in q
        if label.endswith(("position", "median")) or label == "fixed"
    }
    return dict(
        method=j,
        exact=exact,
        tag=right,
        source=p["recording"],
        day=np.repeat(day, n),
        errors=e,
        separation=q["separation"],
        margin=q["margin"],
        rail=r["rail"],
        correctmap=bool(np.all(r["joint"] == ORDER[k])),
        correlations=r["correlations"].tolist(),
        map=r["joint"].astype(int).tolist(),
        assignment=q["assignment"][:, main],
        truth=r["order"],
        rep=sha(path.read_bytes()),
    )


def percentile(x):
    return [float(v) for v in np.quantile(x, [0.025, 0.975])]


def trials(method, correct, file, k):
    primary = method.index("joint")
    controls = [
        i
        for i, n in enumerate(method)
        if n.startswith(("occupy_", "forest_", "boost_", "roll_"))
    ]
    baselines = [i for i, n in enumerate(method) if i != primary]
    assert len(controls) == 7 and len(baselines) >= 30
    sets = {
        "controls": controls,
        "all": baselines,
        "single": [method.index("net_power"), method.index("net_phase")],
    }
    a, inv, counts = np.unique(file, return_inverse=True, return_counts=True)
    total = np.zeros((len(a), len(method)))
    np.add.at(total, inv, correct.astype(float))
    avg = total / counts[:, None]
    parent = np.random.default_rng(5764481 + k)
    acc = {"pooled": [], "files": []}
    for lo in range(0, COPIES, 250):
        samples = parent.multinomial(
            len(a), np.full(len(a), 1.0 / len(a)), size=min(250, COPIES - lo)
        )
        acc["pooled"].append((samples @ total) / (samples @ counts)[:, None])
        acc["files"].append((samples @ avg) / len(a))
    ans = {}
    for tag, bags in acc.items():
        draw = np.concatenate(bags)
        obs = correct.mean(0) if tag == "pooled" else avg.mean(0)
        record = dict(rate=obs[primary], interval=percentile(draw[:, primary]))
        for label, idx in sets.items():
            top = idx[np.argmax(obs[idx])]
            d = draw[:, primary] - draw[:, idx].max(1)
            record[label] = dict(
                best=method[top],
                score=obs[top],
                delta=obs[primary] - obs[top],
                interval=percentile(d),
            )
        ans[tag] = record
    return ans


def describe(d):
    return {
        "scenes": int(len(d)),
        "mean_mm": float(np.mean(d)),
        "median_mm": float(np.median(d)),
        "within_100": float((d <= 100).mean()),
        "p90_mm": float(np.quantile(d, 0.90)),
    }


def summarize(k, group):
    days = list(group)
    first = group[days[0]]
    methods = first["method"]
    main = methods.index("joint")
    assert all(r["method"] == methods for r in group.values())
    join = lambda key: np.concatenate([r[key] for r in group.values()])
    correct = join("exact")
    tags = join("tag")
    n = len(correct)
    m = len(ORDER[k])
    files = join("source")
    assert len(set(files)) == sum(len(set(r["source"])) for r in group.values())
    scores = trials(methods, correct, files, k)

    def sub(v):
        a = correct[v]
        if len(a) == 0:
            return dict(n=0)
        return dict(
            n=len(a),
            hits=int(a[:, main].sum()),
            accuracy=float(a[:, main].mean()),
            per_tag=float(tags[v, main].mean()),
            all_counts={q: int(w) for q, w in zip(methods, a.sum(0))},
        )

    report = {}
    for day, r in group.items():
        local = sub(join("day") == day)
        report[day] = dict(
            **local,
            files=len(np.unique(r["source"])),
            map=r["map"],
            map_correct=r["correctmap"],
            matrix=r["correlations"],
            reference_sha=r["rep"],
            rail=int(r["rail"].any(1).sum()),
            joint_positions=describe(r["errors"]["both_position"]),
        )
    by_method = {
        b: dict(
            correct=int(v.sum()),
            rate=float(v.mean()),
            per_tag=float(t.mean()),
            by_tag=t.sum(0).astype(int).tolist(),
        )
        for b, v, t in zip(methods, correct.T, tags.transpose(1, 0, 2))
    }
    close = join("separation") < CLOSE
    rank = np.argsort(-join("margin"), kind="stable")
    proximity = dict(
        close=sub(close),
        apart=sub(~close),
        top_half=sub(rank[: n // 2]),
        bottom_half=sub(rank[n // 2 :]),
        with_rail=sub(join("rail").any(1)),
        clear=sub(~join("rail").any(1)),
    )
    vis = {}
    for label in first["errors"]:
        v = np.concatenate([q["errors"][label] for q in group.values()])
        vis[label] = dict(**describe(v), each=[describe(col) for col in v.T])
    best = scores["pooled"]["controls"]["best"]
    wins = sum(r["hits"] > r["all_counts"][best] for r in report.values())
    c = scores["pooled"]["controls"]
    gates = dict(
        coverage=n >= 800 and len(set(files)) >= 14,
        mapping=all(r["map_correct"] for r in report.values()),
        accuracy=by_method["joint"]["rate"] >= 0.70,
        per_tag=by_method["joint"]["per_tag"] >= 0.82,
        margin=bool(c["delta"] >= 0.20),
        cluster=c["interval"][0] > 0 and scores["files"]["controls"]["interval"][0] > 0,
        dates=wins * 2 > len(days),
    )
    extra = scores["pooled"]["all"]
    return dict(
        n=n,
        files=len(set(files)),
        m=m,
        group=k,
        gates=gates,
        accept=all(gates.values()),
        superiority=bool(
            all(gates.values())
            and extra["delta"] >= 0.04
            and extra["interval"][0] > 0
            and scores["files"]["all"]["interval"][0] > 0
        ),
        days_won=wins,
        metrics=by_method,
        comparisons=scores,
        date=report,
        subset=proximity,
        locations=vis,
    )


def run(part, mode, folder, out):
    if part != "development":
        lock = HERE / "tracking.lock.json"
        files = read(lock)
        assert all(sha((HERE.parent / p).read_bytes()) == v for p, v in files.items())
        plan = HERE / ("transfer.lock.json" if part == "confirm" else "track.lock.json")
        assert sha(lock.read_bytes()) in read(plan)["snapshot"]["command"]
    mark = folder / (part + ".json")
    if mode == "seal":
        save(mark, seal(part, folder))
        print("forecast SHA", sha(mark.read_bytes()))
        return
    assert seal(part, folder) == read(mark)
    out.mkdir(exist_ok=True, parents=True)
    for k, days in FOLDS[part].items():
        group = {d: grade_day(k, d, folder, out, mode) for d in days}
        report = summarize(k, group)
        report["forecasts"] = sha(mark.read_bytes())
        dest = out / (part + "-" + str(k) + ".json")
        if mode == "record":
            save(dest, report)
        assert read(dest) == report
        print(
            k,
            report["n"],
            report["metrics"]["joint"],
            report["gates"],
            report["comparisons"],
            report["superiority"],
            flush=True,
        )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("action", choices=["seal", "record", "score", "check"])
    a.add_argument("part", choices=sorted(FOLDS), nargs="?", default="pilot")
    a.add_argument("--folder", type=Path, default=LOC)
    a.add_argument("--out", type=Path, default=OUT)
    opt = a.parse_args()
    with threadpool_limits(1):
        run(opt.part, opt.action, opt.folder, opt.out)
