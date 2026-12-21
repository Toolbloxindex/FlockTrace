"""One-pass CPU forecasting on single-vocalizer intervals outside all overlap recordings."""

from sample import HERE, metadata, PARTS, INVENTORY, WAV, groups, fetch, save, sha
from waves import verify
import pilot as p
from split import Sample, decode, inputs
from arrival import medpose, propagation, LEFT, RIGHT
from scipy.io import wavfile
from collections import Counter
import numpy as np
import warnings, hashlib, argparse
import controls, matched

LOCK = HERE / "manifest.json"
PLAN = HERE / "plan.lock.json"
AUDIT = HERE / "forecasts.json"
RESULTS = HERE / "results.json"
SCOPE = {PARTS[0]: (1363, 76, 3), PARTS[1]: (4248, 198, 4)}
RIVALS = "frequency phat soft latency fitted pose tree matched srp_beak srp_body srp_nominal srp_cal2 srp_cal5".split()


def manifest():
    p.guard()
    paths = [
        p.LOCK,
        INVENTORY,
        HERE.parent / "stream/main.json",
        HERE.parent / "stream/ordinary.py",
    ]
    paths += [HERE / i for i in ["sample.py", "waves.py", "test.py", "PROTOCOL.md"]]
    return {f.relative_to(p.ROOT).as_posix(): sha(f) for f in paths}


def locked():
    assert manifest() == p.read(LOCK)
    assert sha(LOCK) in p.read(PLAN)["snapshot"]["command"]


def selected(extra):
    index = p.read(INVENTORY)
    seen = {
        s
        for part in ("train", "tune", "pilot", "bp02", "bp05")
        for _, s in groups(part)
    }
    by = {bird: [] for bird in PARTS}
    for r in metadata(extra):
        q = r["experiment"]
        if q not in PARTS or r["audio_path"] not in index[q]["files"]:
            continue
        assert r["video_stem"] not in seen
        by[q].append(r)
    for bird, rows in by.items():
        n, m, _ = SCOPE[bird]
        assert n == len(rows) == len(set(r["audio_path"] for r in rows))
        assert m == len({r["video_stem"] for r in rows})
    return by


def load(bird, rows):
    import io

    table = p.read(INVENTORY)[bird]["files"]
    data = []
    for r in rows:
        digest = table[r["audio_path"]][1]
        b = (WAV / digest).read_bytes()
        assert hashlib.sha256(b).hexdigest() == digest
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", wavfile.WavFileWarning)
            rate, x = wavfile.read(io.BytesIO(b))
        poses = decode(r["keypoints_3d"])
        assert (
            rate == 24414
            and x.dtype == np.float32
            and x.shape[1:] == (5,)
            and len(x) > 512
        )
        assert poses.shape[1:] == (SCOPE[bird][2], 5, 3)
        assert np.isfinite(x).all() and np.isfinite(poses).all()
        data.append(Sample(x.T.copy(), poses))
    return data


def srp(sample, cal):
    # Candidate-wise GCC-PHAT peak search per equations 4-6, with explicit positional variants.
    x = sample.audio.astype("d")
    x = (x - x.mean(1, keepdims=True)) / np.maximum(1e-12, x.std(1, keepdims=True))
    f = np.fft.rfft(x, axis=1)
    z = f[LEFT] * np.conj(f[RIGHT])
    c = np.fft.irfft(z / (np.abs(z) + 1e-10), n=x.shape[1], axis=1)
    beak = np.median(sample.poses[:, :, 0], axis=0)
    body = np.median(sample.poses.mean(2), axis=0)
    mixed = medpose(sample.poses)

    def score(position, radius, params=None):
        lag = np.rint(propagation(position, params)).astype(int)
        ix = (lag[:, :, None] + np.arange(-radius, radius + 1)) % x.shape[1]
        return c[np.arange(10)[None, :, None], ix].max(2).sum(1)

    fitted = (np.array(cal["locations"]), np.array(cal["delays"]))
    return dict(
        srp_beak=score(beak, 20),
        srp_body=score(body, 20),
        srp_nominal=score(mixed, 20),
        srp_cal2=score(mixed, 2, fitted),
        srp_cal5=score(mixed, 5, fitted),
    )


def formula(data, nets, cal, trees, extra):
    parts = []
    for i in range(0, len(data), 128):
        chunk = data[i : i + 128]
        a, z = p.process(chunk, cal)
        s = p.run(nets, a, z, aux=False)
        if extra:
            tree, other, _ = trees
            s.update(controls.base(a, tree, np.zeros(1, dtype=int)))
            s["matched"] = matched.predict(other, a, z)
            series = [srp(item, cal) for item in chunk]
            for k in series[0]:
                s[k] = np.stack([r[k] for r in series])
            n = s["model"].shape[1]
            for k in range(1, n):
                s["constant" + str(k)] = np.broadcast_to(np.eye(n)[k], (len(chunk), n))
        else:
            s = {"model": s["model"]}
        del a, z
        parts.append(s)
    return {k: np.concatenate([entry[k] for entry in parts]) for k in parts[0]}


def predict_group(rows, data, nets, cal, trees):
    original = formula(data, nets, cal, trees, True)
    # A cyclic shift of grouped rows by the largest group size has no within-source pair.
    ids = np.array([r["video_stem"] for r in rows])
    ix = np.argsort(ids, kind="stable")
    offset = max(Counter(ids).values())
    links = ix.copy()
    links[ix] = np.roll(ix, offset)
    assert (ids[links] != ids).all()
    for key, other in [
        ("deranged", [Sample(data[j].audio, r.poses) for j, r in zip(links, data)]),
        ("reversed", [Sample(r.audio[::-1], r.poses) for r in data]),
    ]:
        original[key] = formula(other, nets, cal, trees, False)["model"]
    return original


def calc(fresh):
    fetch(False)
    assert verify() == 5611
    idx = selected(["keypoints_3d"])
    cal = p.read(p.MODEL / "calibration.json")
    nets = p.nets()
    trees = p.tabular(cal, fresh)
    fingerprints = set()
    import sys

    sys.path.insert(0, str(HERE.parent / "transfer"))
    from shapes import all_inputs

    for part in ("train", "tune", "pilot", "bp02", "bp05"):
        fingerprints.update(p.hash_audio(all_inputs(part)))
    pending = {}
    for bird, rows in idx.items():
        data = load(bird, rows)
        code = p.hash_audio(data)
        assert not fingerprints.intersection(code)
        fingerprints.update(code)
        print(bird, len(data), len(set(code)), flush=True)
        a = predict_group(rows, data, nets, cal, trees)
        packet = HERE / (bird + ".npz")
        if fresh:
            with np.load(packet, allow_pickle=False) as f:
                assert set(f.files) == set(a)
                for k, v in a.items():
                    np.testing.assert_allclose(f[k], v, atol=5.0e-5, rtol=1.0e-5)
                    assert np.array_equal(f[k].argmax(1), v.argmax(1))
        else:
            assert not packet.exists()
            np.savez_compressed(packet, **a)
        pending[bird] = dict(
            sha256=sha(packet),
            inputs=hashlib.sha256("".join(code).encode()).hexdigest(),
            n=len(data),
            unique_inputs=len(set(code)),
        )
        del data
    return dict(lock=sha(LOCK), groups=pending)


def summary(bird, rows, packet):
    n, m, birds = SCOPE[bird]
    y = np.asarray([r["vocalizer_idx"] for r in rows], int)
    assert (y >= 0).all() and (y < birds).all()
    mapping = sorted(
        set((int(r["vocalizer_idx"]), r["bird_name"], r["bird_color"]) for r in rows)
    )
    indices = sorted(set(y.tolist()))
    hits = {}
    with np.load(packet, allow_pickle=False) as data:
        for k in data.files:
            q = data[k]
            assert q.shape == (n, birds) and np.isfinite(q).all()
            hits[k] = (q.argmax(1) == y).astype(float)
    names = ["model", *RIVALS] + [f"constant{k}" for k in range(1, birds)]
    assert set(names) <= hits.keys()
    dates = np.array([r["date"] for r in rows])
    stems, ix = np.unique([r["video_stem"] for r in rows], return_inverse=True)
    count = np.bincount(ix)
    sums = np.stack([np.bincount(ix, weights=hits[k]) for k in names])
    assert len(stems) == m
    choices = np.random.default_rng(413241).multinomial(
        m, np.full(m, 1.0 / m), size=20000
    )

    def score(equal):
        by = sums / count if equal else sums
        den = np.ones(m) if equal else count
        values = by.sum(1) / den.sum()
        v = (choices @ by.T) / (choices @ den)[:, None]
        gap = v[:, 0] - v[:, 1:].max(1)
        best = 1 + int(np.argmax(values[1:]))
        d = sums[0] - sums[best]
        return dict(
            model=float(values[0]),
            rival=names[best],
            best=float(values[best]),
            margin=float(values[0] - values[best]),
            ci=np.quantile(gap, [0.025, 0.975]).tolist(),
            by_file=[int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())],
        )

    def view(t):
        return dict(
            n=int(t.sum()), correct={k: int(v[t].sum()) for k, v in hits.items()}
        )

    by_day = {day: view(dates == day) for day in sorted(set(dates.tolist()))}
    by_id = {str(k): view(y == k) for k in indices}
    wins = sum(
        v["correct"]["model"] > max(v["correct"][k] for k in names[1:])
        for v in by_day.values()
    )
    macro = float(np.mean([v["correct"]["model"] / v["n"] for v in by_id.values()]))
    call, equal = score(False), score(True)
    complete = (
        len(mapping)
        == len(indices)
        == len(set(x[1] for x in mapping))
        == len(set(x[2] for x in mapping))
        == 3
    )
    tests = dict(
        complete=complete,
        raw=call["model"] >= (0.75 if bird == PARTS[0] else 0.65),
        macro=macro >= 0.60,
        margin=call["margin"] >= 0.05,
        uncertainty=call["ci"][0] > 0,
        file_robust=equal["ci"][0] > 0,
        dates=wins >= 2,
        control=call["model"] - float(hits["deranged"].mean()) >= 0.15,
    )
    return dict(
        decision="INCONCLUSIVE"
        if not complete
        else ("GO" if all(tests.values()) else "STOP"),
        tests=tests,
        all=view(np.ones(n, bool)),
        macro=macro,
        dates_won=wins,
        files=m,
        call=call,
        equal=equal,
        mapping=[list(x) for x in mapping],
        by_day=by_day,
        by_id=by_id,
    )


def analyze(old):
    assert old["lock"] == sha(LOCK)
    for bird in PARTS:
        assert sha(HERE / (bird + ".npz")) == old["groups"][bird]["sha256"]
    by = selected(["vocalizer_idx", "bird_name", "bird_color"])
    return {k: summary(k, by[k], HERE / (k + ".npz")) for k in PARTS}


def smoke():
    # Standalone fixture on BP01 data only, covering both candidate counts.
    data = list(inputs("tune"))[:48]
    nets = p.nets()
    cal = p.read(p.MODEL / "calibration.json")
    trees = p.tabular(cal, False)
    rows = [
        dict(
            video_stem=str(i // 8),
            vocalizer_idx=i % 3,
            date=str(i // 16),
            bird_name=str(i % 3),
            bird_color=str(i % 3),
        )
        for i in range(len(data))
    ]
    import io

    for bird, (_, _, n) in SCOPE.copy().items():
        d = [Sample(s.audio, s.poses[:, :n]) for s in data]
        a = predict_group(rows, d, nets, cal, trees)
        f = io.BytesIO()
        np.savez_compressed(f, **a)
        f.seek(0)
        SCOPE[bird] = (48, 6, n)
        t = summary(bird, rows, f)
        print(bird, len(a), "fixture rows", t["all"]["n"])
        assert t["tests"]["complete"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["freeze", "smoke", "forecast", "record", "check", "audit"]
    )
    mode = parser.parse_args().stage
    if mode == "smoke":
        smoke()
        return
    if mode == "freeze":
        assert not LOCK.exists()
        save(LOCK, manifest())
        print(sha(LOCK))
        return
    locked()
    if mode == "forecast":
        assert not AUDIT.exists() and not RESULTS.exists()
        save(AUDIT, calc(False))
        print(sha(AUDIT))
        return
    old = p.read(AUDIT)
    if mode == "check":
        assert old == calc(True)
    result = analyze(old)
    if mode == "record":
        assert not RESULTS.exists()
        save(RESULTS, result)
    assert p.read(RESULTS) == result
    for k, t in result.items():
        print(k, t["decision"], t["tests"], t["call"], t["equal"], t["macro"])
        print(t["mapping"], t["all"])
    print(sha(RESULTS))


if __name__ == "__main__":
    main()
