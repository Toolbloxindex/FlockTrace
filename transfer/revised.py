"""Evaluate the frozen scorer on all available new birds, with prediction before label access."""

from pathlib import Path
import sys
import argparse
from itertools import combinations
import numpy as np
from collections import defaultdict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import pilot, verdict
from pilot import ROOT, guard, read, sha, inputs, labels, Sample, shuffle
from split import groups, select
from shapes import all_inputs
from source import save, fetch
import controls, matched
from verdict import interval

GROUPS = ["bp02", "bp05"]
# Each constant column is a rival. Taking the maximum gives an oracle majority baseline.
verdict.RIVALS.extend(["constant1", "constant2"])
RIVALS = tuple(verdict.RIVALS)
LOCK = HERE / "revised.json"
F = HERE / "predictions.json"
S = HERE / "scores.json"


def snapshot():
    guard()
    items = [
        HERE / "PROTOCOL.md",
        HERE / "SHAPES.md",
        HERE / "shapes.py",
        HERE / "test.py",
        HERE / "sources.json",
        HERE / "plan.lock.json",
        Path(__file__),
        pilot.LOCK,
        ROOT / "pilot/scores.json",
        ROOT / "pilot/predictions.json",
    ]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in items}


def locked():
    assert read(LOCK) == snapshot()
    assert sha(LOCK) in read(HERE / "revised.lock.json")["snapshot"]["command"]


def seen():
    files = set()
    fingerprints = set()
    for part in ("train", "tune", "pilot"):
        files.update(s for _, s in groups(part))
        fingerprints.update(pilot.hash_audio(inputs(part)))
    return files, fingerprints


def calculate(part, net, cal, trees, files, fingerprints):
    stems = {s for _, s in groups(part)}
    assert not files.intersection(stems)
    files.update(stems)
    data = list(all_inputs(part))
    count = 4 if part == "bp05" else 3
    assert all(s.poses.shape[1] == count for s in data)
    hashes = pilot.hash_audio(data)
    assert not fingerprints.intersection(hashes)
    fingerprints.update(hashes)
    x, z = pilot.process(data, cal)
    scores = pilot.run(net, x, z)
    print("Base", part, len(data), flush=True)
    forest, other, _ = trees
    # Constant zero is the first of all constant candidate controls.
    scores.update(controls.base(x, forest, np.zeros(1, dtype=int)))
    scores["matched"] = matched.predict(other, x, z)
    for k in range(1, count):
        scores[f"constant{k}"] = np.eye(count)[np.full(len(data), k, dtype=int)]
    del x, z
    swapped = pilot.run(
        net, *pilot.process([Sample(s.audio, s.poses[:, ::-1]) for s in data[:16]], cal)
    )
    for key in swapped:
        np.testing.assert_allclose(
            swapped[key][:, ::-1], scores[key][:16], atol=5.0e-5, rtol=1.0e-5
        )
    for name, other in [
        ("shuffle", shuffle(data, 150932)),
        ("reversed", [Sample(x.audio[::-1], x.poses) for x in data]),
    ]:
        scores[name] = pilot.run(net, *pilot.process(other, cal), aux=False)["model"]
        print(part, name, flush=True)
    return dict(
        part=part,
        source=sha(LOCK),
        lengths=[s.audio.shape[1] for s in data],
        unique_audio=len(set(hashes)),
        audio_digest=pilot.hashlib.sha256("".join(hashes).encode()).hexdigest(),
        scores={key: v.tolist() for key, v in scores.items()},
    )


def predict(fresh=True):
    fetch(False)
    files, sigs = seen()
    models = pilot.nets()
    cal = read(pilot.MODEL / "calibration.json")
    baselines = pilot.tabular(cal, fresh)
    return {p: calculate(p, models, cal, baselines, files, sigs) for p in GROUPS}


def equal_files(hits, ix, m):
    count = np.bincount(ix)
    by = np.stack(
        [np.bincount(ix, weights=hits[k]) / count for k in ["model", *RIVALS]]
    )
    draw = (
        np.random.default_rng(313779).multinomial(m, np.full(m, 1 / m), size=20000)
        @ by.T
        / m
    )
    base = by.mean(1)
    best = np.argmax(base[1:])
    gap = draw[:, 0] - draw[:, 1:].max(1)
    delta = by[0] - by[1 + best]
    return dict(
        accuracy=dict(zip(["model", *RIVALS], base.tolist())),
        best=RIVALS[best],
        margin=float(base[0] - base[1:].max()),
        ci=interval(gap),
        stronger=int((delta > 0).sum()),
        weaker=int((delta < 0).sum()),
        tie=int((delta == 0).sum()),
    )


def quality(part, v):
    y = labels(part)
    pred = {k: np.asarray(v["scores"][k]).argmax(1) for k in v["scores"]}
    hits = {k: (x == y).astype(float) for k, x in pred.items()}
    rows = list(
        select(
            part,
            [
                "video_stem",
                "bird_color",
                "event_onset_sec",
                "event_offset_sec",
                "overlap_callers",
                "overlap_caller_onset_sec",
                "overlap_caller_offset_sec",
                "overlap_caller_bird_colors",
            ],
        )
    )
    names, ix = np.unique([z["video_stem"] for z in rows], return_inverse=True)
    ids = {t["bird_color"]: int(k) for t, k in zip(rows, y)}
    mismatch = 0
    strict = []
    nested = []
    pairs = []
    wrong = defaultdict(list)
    for i, r in enumerate(rows):
        a, b = r["event_onset_sec"], r["event_offset_sec"]
        allowed = set(r["overlap_callers"])
        mismatch += int(allowed != set(r["overlap_caller_bird_colors"]))
        timed = [
            (u, min(b, z) - max(a, x))
            for u, x, z in zip(
                r["overlap_caller_bird_colors"],
                r["overlap_caller_onset_sec"],
                r["overlap_caller_offset_sec"],
                strict=True,
            )
            if u != r["bird_color"]
        ]
        strict.append(any(u in allowed and k > 0 for u, k in timed))
        nested.append(any(k >= b - a for _, k in timed))
        for k in ["model", "matched"]:
            wrong[k].append(
                int(any(ids.get(u) == pred[k][i] and j > 0 for u, j in timed))
            )
    for file in range(len(names)):
        for i, j in combinations(np.flatnonzero(ix == file), 2):
            a, b = rows[i], rows[j]
            if y[i] != y[j] and min(a["event_offset_sec"], b["event_offset_sec"]) > max(
                a["event_onset_sec"], b["event_onset_sec"]
            ):
                pairs.append((i, j))

    def subset(test):
        return dict(
            n=int(np.sum(test)),
            accuracy={k: float(q[test].mean()) for k, q in hits.items()}
            if np.sum(test)
            else {},
        )

    return dict(
        equal_files=equal_files(hits, ix, len(names)),
        short_disagreement=mismatch,
        both_fields=subset(strict),
        fully_overlapped=subset(nested),
        co_caller_errors={k: sum(z) for k, z in wrong.items()},
        joint_pairs=len(pairs),
        pair_rows=len({int(u) for ij in pairs for u in ij}),
        pairs_both_correct={
            k: sum(int(h[i] * h[j]) for i, j in pairs) for k, h in hits.items()
        },
    )


def assess(part, v):
    assert v["part"] == part and v["source"] == sha(LOCK)
    global RIVALS
    if part == "bp05":
        assert "constant3" not in verdict.RIVALS
        verdict.RIVALS.append("constant3")
        RIVALS = tuple(verdict.RIVALS)
    a = verdict.analyze(part, v, seed=313779)
    a["quality"] = quality(part, v)
    # Replace the temporal pilot thresholds with the specific group-transfer decision.
    a.pop("tests")
    acc = a["accuracy"]
    if part == "bp02":
        sub = a["by_duration"].get("positive", dict(n=0, accuracy={}))
        good = sub["n"] >= 500
        margin = (
            sub["accuracy"]["model"] - max(sub["accuracy"][k] for k in RIVALS)
            if good
            else -1.0
        )
        checks = dict(
            complete=a["n"] == 1667
            and a["recordings"] == 118
            and len(a["identity"]) == 3,
            accuracy=acc["model"] >= 0.75,
            macro=a["macro"]["model"] >= 0.70,
            edge=a["margin"] >= 0.05,
            uncertainty=a["paired_95"][0] > 0,
            daily=a["days_won"] >= 2,
            overlap=good and margin >= 0.05,
            shuffle=acc["model"] - acc["shuffle"] >= 0.20,
        )
        a["tests"] = checks
        a["decision"] = (
            "INCONCLUSIVE"
            if not checks["complete"]
            else ("GO" if all(checks.values()) else "STOP")
        )
    else:
        assert a["n"] == 33
        a["tests"] = dict(descriptive=True)
        a["decision"] = (
            "DIRECTIONAL" if acc["model"] > 0.6 and a["margin"] > 0 else "UNCONFIRMED"
        )
    if part == "bp05":
        assert verdict.RIVALS.pop() == "constant3"
        RIVALS = tuple(verdict.RIVALS)
    return a


def main():
    ap = argparse.ArgumentParser()
    k = ap.add_mutually_exclusive_group(required=True)
    for option in ["freeze", "forecast", "record", "check", "audit"]:
        k.add_argument("--" + option, action="store_true")
    arg = ap.parse_args()
    if arg.freeze:
        assert not LOCK.exists()
        save(LOCK, snapshot())
        print("Locked", sha(LOCK))
        return
    locked()
    if arg.forecast:
        assert not S.exists() and not F.exists()
        save(F, predict(False))
        print("Forecast", sha(F))
        return
    old = read(F)
    if arg.check:
        fresh = predict(True)
        for k in GROUPS:
            pilot.test(old[k], fresh[k])
    score = {k: assess(k, old[k]) for k in GROUPS}
    if arg.record:
        assert not S.exists()
        save(S, score)
    assert read(S) == score
    print(sha(F), sha(S))
    for part, t in score.items():
        print(part)
        verdict.show(t)
        h = t["quality"]["equal_files"]
        print(
            "macro, positive, equal-file, lower",
            t["macro"]["model"],
            t["positive_intersections"],
            h["margin"],
            h["ci"][0],
        )


if __name__ == "__main__":
    main()
