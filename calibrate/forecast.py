"""Fit and evaluate the frozen acoustic scorers without accepting caller labels."""

import argparse
import numpy as np
from unseen import (
    HERE,
    PROJECT,
    FLOCKS,
    STUDIES,
    PLAN,
    HIST,
    read,
    sha,
    partition,
    save,
)
from tables import file, load, arrays
from arrays import series, fit, reference, values, shift, delays, LEFT, RIGHT
from scipy.ndimage import gaussian_filter1d
from mil import inputs, train, predict, save as save_model, restore
from measure import METHODS, meter

FIT = 512
PRIMARY = "adaptive"
TAGS = ["center", "peak1", "peak2", "peak3", "peak5", "smooth1", "smooth2", "smooth3"]
EXTRA = ["uniform", "deranged", "reverse", "contrast", "shuffled_fit", "foreign"]
DIR = HERE / "forecasts"
LOCK = HERE / "manifest.json"
SEAL = HERE / "predictions.json"
CONTRACT = HERE / "pilot.lock.json"
REPLICA = HERE / "transfer.lock.json"


def signatures():
    code = [
        "tables.py",
        "unseen.py",
        "arrays.py",
        "mil.py",
        "forecast.py",
        "evaluate.py",
        "test_fit.py",
        "PROTOCOL.md",
    ]
    other = [
        "bench/indexed.py",
        "bench/waveforms.npz",
        "bench/measure.py",
        "bench/recovered.json",
        "bench/capture.py",
        "bench/recover.py",
        "recovery/crop.py",
        "meter.py",
        "stream/main.json",
    ]
    paths = (
        [HERE / k for k in code]
        + [PROJECT / k for k in STUDIES + other]
        + [file(k) for k in FLOCKS]
        + [HIST, PLAN]
    )
    return {p.relative_to(PROJECT).as_posix(): sha(p.read_bytes()) for p in paths}


def guard():
    assert signatures() == read(LOCK) and partition() == read(PLAN)
    assert sha(LOCK.read_bytes()) in read(CONTRACT)["snapshot"]["command"]


def predictions():
    names = ["configuration.json"] + [
        f"bp0{k}.{z}.npz" for k in FLOCKS for z in ("model", "output")
    ]
    return {name: sha((DIR / name).read_bytes()) for name in names}


def verify():
    guard()
    assert predictions() == read(SEAL)


def nominal(n):
    return METHODS + ["fixed_" + k for k in TAGS] + ["slot_" + str(i) for i in range(n)]


def clocks():
    return ["offset_" + k for k in TAGS]


def names(n):
    return [PRIMARY] + nominal(n) + clocks() + EXTRA


def swapped(files):
    # A shift by the largest block separates files as long as it spans at most half.
    uniq, freq = np.unique(files, return_counts=True)
    order = np.argsort(files, kind="stable")
    lag = int(freq.max())
    assert len(uniq) > 1 and lag * 2 <= len(files)
    ix = np.empty(len(files), int)
    ix[order] = np.roll(order, lag)
    assert np.all(files != files[ix])
    return ix


def reverse(cc):
    jk = np.array(
        [
            np.where((LEFT == 4 - j) & (RIGHT == 4 - i))[0][0]
            for i, j in zip(LEFT, RIGHT)
        ]
    )
    return cc[:, :, jk, ::-1].copy()


def value(cc, pos, cal):
    return shift(gaussian_filter1d(series(cc), 3.0, axis=-1), delays(pos, cal))[0].mean(
        -1
    )


def calibrate(b):
    pos = b["pos"][:FIT]
    a = series(b["cc"][:FIT])
    wrong = swapped(b["files"][:FIT])
    assert np.all(b["days"][:FIT] == min(b["days"])) and min(b["days"][FIT:]) > max(
        b["days"][:FIT]
    )
    return dict(
        joint=fit(a, pos),
        offset=fit(a, pos, rigid=True),
        uniform=fit(a, pos, uniform=True),
        shuffled=fit(a[wrong], pos),
    )


def classify(b, k, systems, model):
    cal = systems[str(k)]
    take = slice(FIT, None)
    files = b["files"][take]
    cc = b["cc"][take]
    pos = b["pos"][take]
    wrong = swapped(files)
    n, m = pos.shape[:2]
    choices = {k: b["ref"][take, j] for j, k in enumerate(METHODS)}
    for t in range(m):
        choices["slot_" + str(t)] = np.full(n, t)
    for name, p in [("fixed", reference()), ("offset", cal["offset"])]:
        scores = values(cc, pos, p)
        assert list(scores) == TAGS
        for tag, v in scores.items():
            choices[name + "_" + tag] = v.argmax(1)
    primary = value(cc, pos, cal["joint"])
    rest = dict(
        adaptive=primary,
        uniform=value(cc, pos, cal["uniform"]),
        shuffled_fit=value(cc, pos, cal["shuffled"]),
        deranged=value(cc[wrong], pos, cal["joint"]),
        reverse=value(reverse(cc), pos, cal["joint"]),
        foreign=np.mean(
            [
                value(cc, pos, other["joint"])
                for j, other in systems.items()
                if j != str(k)
            ],
            axis=0,
        ),
        contrast=predict(model, inputs(b, take, cal["joint"], "cpu")),
    )
    for name, v in rest.items():
        assert v.shape == (n, m) and np.isfinite(v).all()
        choices[name] = v.argmax(1)
    assert set(choices) == set(names(m))
    calls = np.column_stack([choices[q] for q in names(m)]).astype("i1")
    assert calls.min() >= 0 and calls.max() < m
    return dict(
        rows=b["rows"][take],
        names=np.array(names(m)),
        calls=calls,
        physical=primary,
        neural=rest["contrast"],
    )


def forecast(record=False, device="cpu", refit=False):
    guard()
    if record:
        assert not SEAL.exists()
        DIR.mkdir(exist_ok=False)
    else:
        verify()
    timer = meter.Meter(900, device)
    computed = {str(k): calibrate(load(k)) for k in FLOCKS}
    config = DIR / "configuration.json"
    if record:
        save(config, computed)
    systems = read(config)
    for k in FLOCKS:
        b = load(k)
        cal = systems[str(k)]
        for t in cal:
            for field in ["mics", "offsets"]:
                assert np.allclose(
                    cal[t][field], computed[str(k)][t][field], rtol=0.0, atol=0.02
                )
        model_path = DIR / f"bp0{k}.model.npz"
        if record or refit:
            model, stat = train(
                inputs(b, slice(0, FIT), cal["joint"], device),
                b["files"][:FIT],
                b["days"][:FIT],
                519031 + k,
                200,
                timer,
            )
            print(k, "training", stat, flush=True)
            if record:
                save_model(model, model_path)
            if refit:
                u = inputs(b, slice(FIT, None), cal["joint"], "cpu")
                y = predict(model.to("cpu"), u)
                z = predict(restore(model_path, False), u)
                print(
                    k,
                    "refit test agreement",
                    float(np.mean(y.argmax(1) == z.argmax(1))),
                    flush=True,
                )
        model = restore(model_path, False)
        pred = classify(b, k, systems, model)
        out = DIR / f"bp0{k}.output.npz"
        if record:
            with out.open("xb") as f:
                np.savez_compressed(f, **pred)
        old = arrays(out)
        assert set(old) == set(pred)
        for tag, y in pred.items():
            if tag in ("physical", "neural"):
                assert np.allclose(y, old[tag], atol=2.0e-5, rtol=1.0e-6)
            else:
                assert np.array_equal(y, old[tag]), tag
        # Independently confirm the decisions with a fresh floating point fit.
        p = value(b["cc"][FIT:], b["pos"][FIT:], computed[str(k)]["joint"])
        print(
            k,
            "verified",
            len(p),
            "refit physical disagreements",
            int(np.sum(p.argmax(1) != old["calls"][:, 0])),
            flush=True,
        )
        timer.step(f"complete {k}")
    if record:
        save(SEAL, predictions())
    verify()
    print(
        "Forecast seal",
        sha(SEAL.read_bytes()),
        "seconds",
        round(timer.points[-1]["wall"], 3),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["freeze", "record", "check", "refit"])
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    a = p.parse_args()
    if a.stage == "freeze":
        assert partition() == read(PLAN)
        save(LOCK, signatures())
        print(sha(LOCK.read_bytes()))
    else:
        forecast(a.stage == "record", a.device, a.stage == "refit")
