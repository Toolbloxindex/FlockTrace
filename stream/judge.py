"""Evaluate acoustic-only time and location proposals after locking their hashes."""

from events import rows, paths, SIZES, ROOT, sha, save
from field import HZ, STEP, K, read
import run
import numpy as np
from scipy.optimize import linear_sum_assignment
import argparse, collections

MAIN = "learn_field"
BASE = [
    a + "_" + b
    for a in ("intensity", "flux", "phase", "delayed", "boost")
    for b in ("phase", "peak", "posterior", "prior", "window")
]
BLENDS = [
    "learn_posterior",
    "learn_peak",
    "learn_phase",
    "learn_window",
    "learn_prior",
    "boost_field",
    "delayed_field",
    "flux_field",
    "phase_field",
    "intensity_field",
]
LOCK = ROOT / "manifest.json"
PLAN = ROOT / "plan.lock.json"
SECONDS = STEP / HZ
ANCHOR = ROOT / "anchors.json"


def snapshot():
    code = run.hashcode()
    for key in [
        "PROTOCOL.md",
        "development.json",
        "events.json",
        "events.py",
        "matches.py",
        "judge.py",
        "nearby.py",
        "files.json",
        "layout.py",
        "timeline.py",
        "main.json",
        "ordinary.py",
    ]:
        code["stream/" + key] = sha(ROOT / key)
    return code


def guard():
    assert snapshot() == read(LOCK)
    assert sha(LOCK) in read(PLAN)["snapshot"]["command"]


def forecast(tag, folder):
    info = read(folder / "training.json")
    assert info["program"] == run.hashcode() and info["part"] == tag
    assert info["steps"] == (run.UPDATES if tag == "pilot" else 0)
    assert info["seed"] == run.DEFAULT_SEED and info["n"] == SIZES[tag][2]
    assert info["sha256"] == sha(ROOT / "pilot/final.npz")
    assert info["steps_trace"][-1]["tag"] == "end"
    pieces = []
    for f, sig in sorted(info["packets"].items()):
        path = folder / f
        assert path.parent == folder and sha(path) == sig
        with np.load(path, allow_pickle=False) as v:
            pieces.append({k: v[k] for k in v.files})
    pack = {k: np.concatenate([q[k] for q in pieces]) for k in pieces[0]}
    cases = read(ANCHOR)["cases"][tag]
    assert pack["ids"].tolist() == [r[0] for r in cases]
    assert set(pack) == {MAIN, "reverse", "ids", "origin", "lengths", *BASE, *BLENDS}
    for key in (MAIN, "reverse", *BASE, *BLENDS):
        v = pack[key]
        assert v.shape == (len(cases), K, 4) and v.dtype == np.int16
        t = np.sort(v[:, :, 0].astype(int), axis=1)
        assert (
            np.all(t >= 0)
            and np.all(t * STEP < pack["lengths"][:, None])
            and np.all(np.diff(t, axis=1) >= 8)
        )
    return pack


def match(matrix):
    ii, jj = linear_sum_assignment(~matrix)
    good = matrix[ii, jj]
    return np.column_stack([ii[good], jj[good]])


def count(q, origin, targets, pose, shift=0):
    # A true target can be matched to at most one proposal and vice versa.
    t = np.asarray(q[:, 0], float) * SECONDS + shift - origin
    a, b = targets[:, 0], targets[:, 1]
    direct = (t[:, None] >= a) & (t[:, None] <= b)
    loose = (t[:, None] >= a - 0.02) & (t[:, None] <= b + 0.02)
    d = np.linalg.norm(q[:, None, 1:].astype(float) - targets[None, :, 2:], axis=-1)
    exact = direct & (d <= 75.0)
    located = match(exact)
    near = np.linalg.norm(q[:, None, None, 1:] - pose[None], axis=-1).min(-1)
    closest = d <= near + 1e-8
    stats = [
        len(located),
        len(match(direct)),
        len(match(direct & (d <= 150))),
        len(match(loose & (d <= 150))),
        len(match(exact[:6])),
        len(match(exact & closest)),
        len(match(direct & closest)),
        len(match(exact[:3])),
    ]
    return stats, located


def interval(z):
    return np.quantile(z, [0.025, 0.975]).tolist()


def best(summary, cols):
    return max(cols, key=lambda k: summary[k])


def paired(values, weights, names):
    point = values.sum(1) / weights.sum()
    p = 1 + int(np.argmax(point[1:]))
    m = len(weights)
    draw = np.random.default_rng(433109).multinomial(m, np.full(m, 1 / m), size=20000)
    x = draw @ values.T / (draw @ weights)[:, None]
    edge = x[:, 0] - x[:, 1:].max(1)
    return dict(
        model=float(point[0]),
        rates=interval(x[:, 0]),
        top=names[p],
        baseline=float(point[p]),
        lead=float(point[0] - point[p]),
        ci=interval(edge),
        frequencies=[
            int((values[0] > values[p]).sum()),
            int((values[0] == values[p]).sum()),
            int((values[0] < values[p]).sum()),
        ],
    )


METRICS = (
    "strict",
    "time",
    "wide",
    "forgiving",
    "six",
    "strict_nearest",
    "time_nearest",
    "three",
)


def report(tag, z, series, exhibits):
    n, m, b = SIZES[tag]
    assert len(z) == b and sum(r["n"] for r in z) == n
    files, ix = np.unique([r["stem"] for r in z], return_inverse=True)
    assert len(files) == m
    w = np.bincount(ix, weights=[r["n"] for r in z])
    names = [MAIN, *BASE]
    mat = {key: np.asarray(v, dtype=int) for key, v in series.items()}
    tab = {method: dict(zip(METRICS, q.sum(0).tolist())) for method, q in mat.items()}

    def view(t, keys):
        c = np.stack([np.bincount(ix, weights=mat[key][:, t]) for key in keys])
        return paired(c, w, keys)

    matrix = np.stack([np.bincount(ix, weights=mat[k][:, 0]) for k in names])
    primary = paired(matrix, w, names)
    equal = paired(matrix / w, np.ones(m), names)
    days = {}
    for day in sorted(set(r["day"] for r in z)):
        take = np.array([r["day"] == day for r in z])
        v = {k: int(p[take, 0].sum()) for k, p in mat.items()}
        k = best(v, BASE)
        days[day] = dict(
            n=sum(r["n"] for r in z if r["day"] == day),
            correct=v[MAIN],
            best=k,
            control=v[k],
        )
    a = primary["model"]
    checks = dict(
        complete=n >= 400 and m >= 20,
        raw=a >= 0.45,
        edge=primary["lead"] >= 0.05,
        positive=primary["ci"][0] > 0,
        per_file=equal["lead"] > 0,
        days=sum(x["correct"] > x["control"] for x in days.values()) >= 2,
        shift=a - tab["shift"]["strict"] / n >= 0.20,
        reverse=a - tab["reverse"]["strict"] / n >= 0.20,
    )
    all_near = paired(
        np.stack([np.bincount(ix, weights=mat[k][:, 0]) for k in names + BLENDS]),
        w,
        names + BLENDS,
    )
    return dict(
        part=tag,
        n=n,
        recordings=m,
        windows=b,
        guesses=b * K,
        decision="INCONCLUSIVE"
        if not checks["complete"]
        else ("GO" if all(checks.values()) else "STOP"),
        primary=primary,
        equal_file=equal,
        checks=checks,
        by_date=days,
        controls=tab,
        half=view(4, names),
        broad=view(3, names),
        all_hybrids=all_near,
        windows_table=z,
        targets=exhibits,
    )


def assess(tag, pred):
    a, m = paths()
    g = rows(a, m, tag)
    lookup = a["cases"][tag]
    series = collections.defaultdict(list)
    index = []
    exhibits = []
    for i, (j, path, t0, _) in enumerate(lookup):
        events = m[str(j)]
        y = []
        targets = []
        poses = []
        r = events[0]
        if len(set(e["source"] for e in events)) != 1:
            raise ValueError("multiple sources")
        for t in events:
            xyz, k = g[t["path"]]
            y.append(k)
            poses.append(xyz)
            targets.append([t["a"] - t0, t["b"] - t0, *xyz[k]])
        targets = np.array(targets)
        poses = np.stack(poses)
        original = pred["origin"][i]
        sec = pred["lengths"][i] / HZ
        assert np.all(targets[:, 0] + original > -0.002) and np.all(
            targets[:, 1] + original < sec + 0.002
        )
        assert np.all(np.linalg.norm(targets[:, 2:], axis=1) > 50)
        passes = {}
        for name in [MAIN, *BASE, *BLENDS, "reverse", "shift"]:
            proposal = pred[MAIN if name == "shift" else name][i]
            if name == "shift":
                proposal = proposal.copy()
                proposal[:, 0] = np.mod(
                    proposal[:, 0].astype(int) + round(1.0 / SECONDS),
                    int(sec / SECONDS),
                )
            stats, loc = count(proposal, original, targets, poses)
            series[name].append(stats)
            passes[name] = stats[0]
            if name == MAIN:
                matched = {int(col): int(row) for row, col in loc}
                for slot, v in enumerate(targets):
                    exhibits.append(
                        dict(
                            window=i,
                            item=events[slot]["row"],
                            winner=matched.get(slot),
                            target=y[slot],
                            onset=round(float(v[0] + original), 6),
                            offset=round(float(v[1] + original), 6),
                            mm=np.round(v[2:], 2).tolist(),
                        )
                    )
        index.append(
            dict(window=j, day=r["date"], stem=r["source"], n=len(events), hits=passes)
        )
    return report(tag, index, series, exhibits)


def brief(t):
    print(t["part"], t["decision"], t["n"], t["checks"])
    print("Primary", t["primary"])
    print("All", t["all_hybrids"])
    print("Days", t["by_date"])
    print("Six, broad", t["half"], t["broad"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["freeze", "verify", "record", "check"])
    p.add_argument("--tag", choices=["pilot", "bp02"], default="pilot")
    args = p.parse_args()
    if args.stage == "freeze":
        assert not LOCK.exists()
        save(LOCK, snapshot())
        print(sha(LOCK))
    else:
        guard()
        folder = ROOT / args.tag
        before = forecast(args.tag, folder)
        print("Validated forecasts", args.tag, len(before["ids"]))
        if args.stage != "verify":
            grade = assess(args.tag, before)
            end = folder / "result.json"
            if args.stage == "record":
                assert not end.exists()
                save(end, grade)
            assert read(end) == grade
            brief(grade)
            print(sha(end))
