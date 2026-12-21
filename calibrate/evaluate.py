"""Join the official caller slots only after recording the blinded choices."""

import argparse
import numpy as np
from forecast import (
    HERE,
    PROJECT,
    verify,
    SEAL,
    DIR,
    PRIMARY,
    REPLICA,
    sha,
    read,
    save,
    nominal,
    clocks,
    names,
    arrays,
)
from unseen import PATHS, PLAN, checked, date, source, flock
from capture import SHORT


def grades(k, rows):
    import pyarrow.parquet as pq

    keys = checked(arrays(PATHS))
    wanted = [keys[j] for j in rows]
    assert all(flock(name) == k for name in wanted)
    labels = {}
    for rec in SHORT["files"]:
        p = PROJECT / "cache" / "ordinary" / rec["name"]
        assert sha(p.read_bytes()) == rec["sha256"]
        view = pq.read_table(
            p,
            columns=["audio_path", "vocalizer_idx", "video_stem", "date", "experiment"],
            filters=[
                ("experiment", "=", "juvExpBP0" + str(k)),
                ("audio_path", "in", wanted),
            ],
            use_threads=False,
        )
        for t in view.to_pylist():
            name = t["audio_path"]
            assert (
                name not in labels
                and date(name) == t["date"]
                and source(name) == t["video_stem"]
            )
            assert t["experiment"] == "juvExpBP0" + str(k)
            labels[name] = int(t["vocalizer_idx"])
    assert len(labels) == len(wanted)
    return np.array([labels[name] for name in wanted], dtype="i1")


def aggregate(files, hits):
    uniq, idx = np.unique(files, return_inverse=True)
    total = np.zeros((len(uniq), hits.shape[1]))
    np.add.at(total, idx, hits)
    return total, np.bincount(idx).astype(float)


def boot(files, hits, cols, k, reps=20000):
    total, count = aggregate(files, hits)
    n = len(count)
    rng = np.random.default_rng(952731 + k)
    tables = {"call": [], "recording": []}
    for lo in range(0, reps, 250):
        w = rng.multinomial(n, np.full(n, 1.0 / n), size=min(250, reps - lo)).astype(
            float
        )
        tables["call"].append(w @ total / (w @ count)[:, None])
        tables["recording"].append(w @ (total / count[:, None]) / n)
    return {key: np.concatenate(v) for key, v in tables.items()}


def interval(x):
    return [float(v) for v in np.quantile(x, [0.025, 0.975])]


def compare(hits, files, cols, draws, subset):
    where = [cols.index(k) for k in subset]
    total, count = aggregate(files, hits)
    means = {
        "call": total.sum(0) / count.sum(),
        "recording": (total / count[:, None]).mean(0),
    }
    out = {}
    for key, v in means.items():
        best = where[int(np.argmax(v[where]))]
        diff = draws[key][:, 0] - draws[key][:, where].max(-1)
        out[key] = dict(
            accuracy=float(v[0]),
            rival=cols[best],
            best=float(v[best]),
            margin=float(v[0] - v[best]),
            ci=interval(diff),
        )
    return out


def metrics(k, rows, calls, cols, physical, y, reps=20000):
    n, m = physical.shape
    assert (m == 3 if k == 2 else m == 4) and len(rows) == len(y) == len(calls) == n
    assert y.min() >= 0 and y.max() < m
    assert np.array_equal(calls[:, 0], physical.argmax(1)) and cols == names(m)
    idx = arrays(PATHS)
    paths = idx["path"][rows].astype(str)
    days = np.array([date(t) for t in paths])
    files = np.array([source(t) for t in paths])
    listed = idx["size"][rows] > 0
    hits = (calls == y[:, None]).astype(float)
    ref = nominal(m)
    contrasts = {
        "nominal": ref,
        "clock": clocks(),
        "learned": ["contrast"],
        "foreign": ["foreign"],
        "uniform": ["uniform"],
        "all_controls": ref + clocks() + ["uniform", "foreign", "contrast"],
    }
    draws = boot(files, hits, cols, k, reps)
    summary = {
        tag: compare(hits, files, cols, draws, s) for tag, s in contrasts.items()
    }
    daily = {}
    for t in np.unique(days):
        take = days == t
        v = hits[take].sum(0).astype(int)
        daily[str(t)] = dict(
            n=int(take.sum()),
            correct=int(v[0]),
            best_nominal=max(int(v[cols.index(q)]) for q in ref),
            best_clock=max(int(v[cols.index(q)]) for q in clocks()),
            learned=int(v[cols.index("contrast")]),
        )

    def counts(take):
        return dict(
            n=int(take.sum()),
            correct={q: int(v) for q, v in zip(cols, hits[take].sum(0), strict=True)},
        )

    by_slot = {str(j): counts(y == j) for j in np.unique(y)}
    macro = float(np.mean([v["correct"][PRIMARY] / v["n"] for v in by_slot.values()]))
    order = np.sort(physical, axis=1)
    confidence = order[:, -1] - order[:, -2]
    selected = np.lexsort((rows, -confidence))
    curve = {}
    for p in (5, 10, 25, 50, 75, 100):
        take = np.zeros(n, bool)
        take[selected[: n * p // 100]] = True
        curve[str(p)] = dict(
            n=int(take.sum()),
            correct=int(hits[take, 0].sum()),
            risk=float(1 - hits[take, 0].mean()),
            slots=np.bincount(y[take], minlength=m).tolist(),
            recordings=int(len(np.unique(files[take]))),
        )
    confusion = np.zeros((m, m), int)
    np.add.at(confusion, (y, calls[:, 0]), 1)
    base = summary["nominal"]
    edge = summary["clock"]
    passed = dict(
        complete=n == {1: 8307, 2: 3830, 5: 926}[k],
        accuracy=base["call"]["accuracy"] >= 0.70,
        macro=macro >= 0.60,
        gain=base["call"]["margin"] >= 0.05,
        call_interval=base["call"]["ci"][0] > 0,
        recording_interval=base["recording"]["ci"][0] > 0,
        day_wins=2 * sum(v["correct"] > v["best_nominal"] for v in daily.values())
        > len(daily),
        swap_loss=bool((hits[:, 0] - hits[:, cols.index("deranged")]).mean() >= 0.15),
        reverse_loss=bool((hits[:, 0] - hits[:, cols.index("reverse")]).mean() >= 0.15),
    )
    gain_clock = (
        edge["call"]["margin"] >= 0.02
        and edge["call"]["ci"][0] > 0
        and edge["recording"]["ci"][0] > 0
    )
    return dict(
        n=n,
        files=len(np.unique(files)),
        all=counts(np.ones(n, bool)),
        macro=macro,
        confusion=confusion.tolist(),
        by_day=daily,
        by_slot=by_slot,
        listed=counts(listed),
        derived=counts(~listed),
        vs=summary,
        accuracy_interval=interval(draws["call"][:, 0]),
        by_confidence=curve,
        checks=passed,
        decision="PASS" if all(passed.values()) else "STOP",
        clock_advantage=gain_clock,
    )


def run(group, record=False, fetch=False):
    verify()
    if group == "confirm":
        assert sha(SEAL.read_bytes()) in read(REPLICA)["snapshot"]["command"]
    for k in [1] if group == "pilot" else [2, 5]:
        saved = DIR / f"bp0{k}.output.npz"
        z = arrays(saved)
        assert np.array_equal(z["rows"], read(PLAN)[str(k)]["test"])
        label = HERE / f"bp0{k}.reference.npy"
        if record:
            with label.open("xb") as f:
                np.save(f, grades(k, z["rows"]), allow_pickle=False)
        y = np.load(label, allow_pickle=False)
        if fetch:
            assert np.array_equal(y, grades(k, z["rows"]))
        q = metrics(k, z["rows"], z["calls"], z["names"].tolist(), z["physical"], y)
        target = HERE / f"bp0{k}.result.json"
        if record:
            save(target, q)
        assert read(target) == q
        print(
            k,
            q["decision"],
            q["checks"],
            q["all"],
            q["macro"],
            q["vs"]["nominal"],
            q["vs"]["clock"],
            q["by_confidence"]["50"],
            sha(target.read_bytes()),
            flush=True,
        )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage", choices=["record", "check"])
    a.add_argument("group", choices=["pilot", "confirm"])
    a.add_argument("--verify-source", action="store_true")
    x = a.parse_args()
    run(x.group, x.stage == "record", x.verify_source)
