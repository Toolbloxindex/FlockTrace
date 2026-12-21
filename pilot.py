"""Freeze and replay the forecaster. Raw targets are loaded by verdict.analyze only after a forecast exists."""

from meter import torch
from source import save, sha, ROOT, fetch
from split import groups, inputs, labels, Sample
from verdict import analyze, read, show
import controls, evidence, tiles, matched, voice
import hashlib, argparse
import numpy as np

MODEL = ROOT / "frozen"
TAGS = ["first", "direct", "replica", "tile", "west", "east", "without"]
SOURCE = "source.py split.py arrival.py evidence.py controls.py matched.py meter.py voice.py tiles.py verdict.py pilot.py sources.json plan.lock.json METHOD.md".split()
RECORD = ROOT / "pilot"
LOCK = RECORD / "manifest.json"


def snapshot():
    files = (
        [ROOT / p for p in SOURCE]
        + [MODEL / "calibration.json"]
        + [MODEL / t / n for t in TAGS for n in ("training.json", "weights.npz")]
    )
    for t in TAGS:
        assert (
            sha(MODEL / t / "weights.npz")
            == read(MODEL / t / "training.json")["sha256"]
        )
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in files}


def guard():
    assert snapshot() == read(LOCK)


def nets():
    return {
        t: voice.loadnet(MODEL / t / "weights.npz", "cpu", t != "direct")
        if t in TAGS[:3]
        else tiles.loadnet(MODEL / t / "weights.npz")
        for t in TAGS
    }


def run(nets, a, z, aux=True):
    x = voice.to_torch(a, "cpu")
    q = torch.from_numpy(z)
    predictions = {t: voice.infer(nets[t], x).numpy() for t in TAGS[:3]}
    predictions.update({t: tiles.logits(nets[t], q).numpy() for t in TAGS[3:6]})
    if aux:
        erase = q.clone()
        erase[:, :, [1, 4, 5]] = 0
        predictions["without"] = tiles.logits(nets["without"], erase).numpy()
    predictions["arrival"] = np.mean([predictions[t] for t in TAGS[:3]], 0)
    predictions["spectral"] = np.mean([predictions[t] for t in TAGS[3:6]], 0)
    predictions["model"] = (predictions["arrival"] + 2 * predictions["spectral"]) / 3
    return predictions


def process(data, cal):
    return evidence.transform(data, cal), tiles.build(data, cal)


def tabular(cal, from_sources):
    y = labels("train")
    if from_sources:
        data = list(inputs("train"))
        local = evidence.calibrate(data, y)
        for k in ("locations", "delays", "offsets"):
            np.testing.assert_allclose(local[k], cal[k], rtol=0, atol=0.01)
        a, z = process(data, cal)
    else:
        a = controls.cached("train")
        z = tiles.load("train")
    return controls.train(a, y), matched.fit(a, z, y), y


def compare(c, a, z):
    tree, other, y = c
    result = controls.base(a, tree, y)
    result["matched"] = matched.predict(other, a, z)
    return result


def hash_audio(data):
    return [
        hashlib.sha256(np.ascontiguousarray(s.audio).tobytes()).hexdigest()
        for s in data
    ]


def shuffle(data, seed):
    n = len(data)
    rng = np.random.default_rng(seed)
    ix = np.arange(n)
    while (ix == np.arange(n)).any():
        ix = rng.permutation(n)
    return [Sample(data[k].audio, x.poses) for k, x in zip(ix, data)]


def forecast(part, fresh=True):
    guard()
    fetch(False)
    assert part in ["tune", "pilot"]
    other = ["train"] if part == "tune" else ["train", "tune"]
    known = set()
    for x in other:
        assert not set(k for _, k in groups(x)).intersection(k for _, k in groups(part))
        known.update(hash_audio(inputs(x)))
    cal = read(MODEL / "calibration.json")
    m = nets()
    c = tabular(cal, fresh)
    data = list(inputs(part))
    fingerprints = hash_audio(data)
    assert not known.intersection(fingerprints)
    a, z = process(data, cal)
    scores = run(m, a, z)
    scores.update(compare(c, a, z))
    # Check candidate permutation through the whole signal processing path.
    tmp = [Sample(s.audio, s.poses[:, ::-1]) for s in data[:16]]
    flipped = run(m, *process(tmp, cal))
    for key in flipped:
        np.testing.assert_allclose(
            flipped[key][:, ::-1], scores[key][: len(tmp)], atol=5.0e-5, rtol=1.0e-5
        )
    for name, other in [
        ("shuffle", shuffle(data, 150932)),
        ("reversed", [Sample(x.audio[::-1], x.poses) for x in data]),
    ]:
        scores[name] = run(m, *process(other, cal), aux=False)["model"]
    return dict(
        part=part,
        source=sha(LOCK),
        lengths=[s.audio.shape[1] for s in data],
        unique_audio=len(set(fingerprints)),
        audio_digest=hashlib.sha256("".join(fingerprints).encode()).hexdigest(),
        scores={key: v.tolist() for key, v in scores.items()},
    )


def test(old, new):
    assert {k: v for k, v in old.items() if k != "scores"} == {
        k: v for k, v in new.items() if k != "scores"
    }
    assert set(old["scores"]) == set(new["scores"])
    for k, v in old["scores"].items():
        x, y = np.array(v), np.array(new["scores"][k])
        np.testing.assert_allclose(x, y, atol=5.0e-5, rtol=1.0e-5)
        assert np.array_equal(x.argmax(1), y.argmax(1)), k


def main():
    p = argparse.ArgumentParser(description=__doc__)
    a = p.add_mutually_exclusive_group(required=True)
    for k in ["freeze", "rehearse", "forecast", "record", "check", "audit"]:
        a.add_argument("--" + k, action="store_true")
    opt = p.parse_args()
    f = RECORD / "predictions.json"
    target = RECORD / "scores.json"
    if opt.freeze:
        RECORD.mkdir(exist_ok=True)
        assert not LOCK.exists()
        save(LOCK, snapshot())
        print("Locked", sha(LOCK))
        return
    guard()
    if opt.rehearse:
        v = forecast("tune", False)
        show(analyze("tune", v))
        return
    if opt.forecast:
        assert not f.exists() and not target.exists()
        save(f, forecast("pilot", False))
        print("Forecast", sha(f))
        return
    v = read(f)
    assert v["source"] == sha(LOCK)
    if opt.check:
        test(v, forecast("pilot", True))
    if opt.record:
        assert not target.exists()
        save(target, analyze("pilot", v))
    z = read(target)
    assert z == analyze("pilot", v)
    print(sha(f), sha(target))
    show(z)


if __name__ == "__main__":
    main()
