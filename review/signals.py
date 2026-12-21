"""Independent BP01 signal audit. Emit only derived aggregate quantities."""

from collections import defaultdict, Counter
import sys
import numpy as np
from scipy import signal, fft
from sklearn.ensemble import ExtraTreesClassifier
from panel import Path, read, sha, stream, inspect, save, FS
from contrast import clusters


def slots(a):
    # A two-channel 64-bit search key. Confirm all five channels after a hit.
    return np.ascontiguousarray(a[:2].T).view(np.uint64).ravel()


def fingerprints(records):
    # Index every 64th pilot sample. A segment of length 127 must contain
    # a full 64-sample block starting at an indexed position.
    probes = defaultdict(list)
    poses = defaultdict(set)
    clips = defaultdict(set)
    trial = [i for i, r in enumerate(records) if r["part"] == 2]
    distinct = lambda a: sha(a.tobytes())
    for i in trial:
        a = records[i]["audio"]
        for k in range(0, a.shape[1] - 63, 64):
            probes[int(slots(a[:, k : k + 1])[0])].append((i, k))
    keys = np.array(sorted(probes), dtype=np.uint64)
    results = set()
    for j, r in enumerate(records):
        for frame in r["keypoints_3d"]:
            poses[distinct(frame)].add(j)
        for key in ["audio", "keypoints_3d", "accelerometer"]:
            clips[(key, distinct(r[key]))].add(j)
        a = r["audio"]
        points = slots(a)
        ix = np.searchsorted(keys, points).clip(0, len(keys) - 1)
        for t in np.flatnonzero(points == keys[ix]):
            for i, k in probes[int(points[t])]:
                if j == i:
                    continue
                pair = tuple(sorted([i, j]))
                if pair in results:
                    continue
                if np.array_equal(a[:, t : t + 64], records[i]["audio"][:, k : k + 64]):
                    results.add(pair)

    def across(indices):
        return len(set(records[k]["part"] for k in indices)) > 1

    same_split = [(i, j) for i, j in results if not across([i, j])]
    return dict(
        pilot_segments_cross_split=sum(across(pair) for pair in results),
        pilot_segment_pairs=len(same_split),
        segment_cross_stem=sum(
            records[i]["stem"] != records[j]["stem"] for i, j in same_split
        ),
        pose_frames_cross_split=sum(map(across, poses.values())),
        pose_frames_reused_pilot=sum(
            len(set(s).intersection(trial)) > 1 for s in poses.values()
        ),
        clips_cross_split={
            key: sum(across(s) for (a, _), s in clips.items() if a == key)
            for key in ["audio", "keypoints_3d", "accelerometer"]
        },
    )


def check_times(q):
    n = np.array([r["audio"].shape[1] for r in q])
    diff = n - FS * np.array([r["hi"] - r["lo"] + 0.02 for r in q])
    frame_errors = []
    paired = []
    for i, r in enumerate(q):
        a, b, v = r["audio"], r["accelerometer"], r["keypoints_3d"]
        assert (
            a.shape == (5, n[i])
            and b.shape == (4, n[i])
            and v.shape == (r["n_frames"], 4, 5, 3)
        )
        assert np.isfinite(a).all() and np.isfinite(b).all()
        frame_errors.append(not np.isfinite(v).all())
        for s in q[:i]:
            if r["stem"] != s["stem"]:
                continue
            overlap = min(r["hi"], s["hi"]) - max(r["lo"], s["lo"]) + 0.02
            if overlap < 0.001:
                continue
            u, w = sorted([r, s], key=lambda z: z["lo"])
            x, y = u["audio"], w["audio"]
            lag = int(round((w["lo"] - u["lo"]) * FS))

            def agree(delta):
                off = lag + delta
                left = max(0, -off)
                right = min(y.shape[1], x.shape[1] - off)
                sl1, sl2 = slice(off + left, off + right), slice(left, right)
                return (
                    np.array_equal(x[:, sl1], y[:, sl2]),
                    np.array_equal(
                        u["accelerometer"][:, sl1], w["accelerometer"][:, sl2]
                    ),
                )

            choices = [(agree(d), d) for d in range(-4, 5)]
            paired.append(max(choices))
    return dict(
        n=len(q),
        length_error_samples=float(abs(diff).max()),
        nonfinite_pose=sum(frame_errors),
        intersecting_1ms=len(paired),
        aligned_mic=sum(a for (a, b), d in paired),
        aligned_body=sum(b for (a, b), d in paired),
        max_alignment_error_samples=max(abs(d) for (a, b), d in paired if a),
    )


def bodies(q, pred, official):
    # First replicate the registered energy diagnostic, then isolate parts
    # whose annotation shows only the focal bird. Exclude 3 ms near edges.
    filt = signal.butter(4, [450, 1200], fs=FS, btype="bandpass", output="sos")
    audit = []
    bands = []
    edge = []
    for i, r in enumerate(q):
        a = r["accelerometer"].astype(float)
        n = a.shape[1]
        f = fft.rfftfreq(n, 1 / FS)
        bins = (f > 450) & (f < 1200)
        power = abs(fft.rfft(a * np.hanning(n), axis=1)[:, bins]) ** 2
        band = power.mean(axis=1).argmax()
        assert band == official["rows"][i]["body"]
        energy = signal.sosfiltfilt(filt, a, axis=1) ** 2
        time = r["lo"] - 0.01 + (np.arange(n) + 0.5) / FS
        active = (time >= r["lo"] + 0.003) & (time < r["hi"] - 0.003)
        other = np.zeros((4, n), bool)
        for k, x, y in r["allcalls"]:
            if k != r["slot"]:
                other[k] |= (time >= x - 0.003) & (time < y + 0.003)
        solo = active & ~other.any(axis=0)
        y = r["slot"]
        p = pred[i]
        # A purely temporal sensor check for fully covered calls. Divide
        # central band power by the geometric mean of pre/post power.
        left = (time < r["lo"] - 0.002) & (time >= r["lo"] - 0.009)
        right = (time > r["hi"] + 0.002) & (time <= r["hi"] + 0.009)
        score = energy[:, active].mean(axis=1) / np.sqrt(
            (energy[:, left].mean(axis=1) + 1.0e-10)
            * (energy[:, right].mean(axis=1) + 1.0e-10)
        )
        edge.append(int(score.argmax()))
        eligible = solo.sum() >= FS * 0.020
        winner = int(energy[:, solo].mean(axis=1).argmax()) if eligible else -1
        bands.append([y, band, p, winner])
        # Screen for shared fixed-phase electrical pickup using birds with
        # no timed call anywhere in the crop. PHAT, no lag fitting per row.
        x = np.concatenate([r["audio"], a]).astype(float)
        fx = fft.rfft((x - x.mean(axis=1, keepdims=True)) * np.hanning(n))
        unit = fx / np.maximum(abs(fx), 1.0e-14)
        eligible = np.flatnonzero(~other.any(axis=1) & (np.arange(4) != y))
        cross = unit[:5, None, :] * unit[None, 5:, :].conj()
        ranges = []
        for lo, hi in [(375, 9200), (6500, 9200)]:
            use = (f >= lo) & (f <= hi)
            c = fft.irfft(cross * use, n=n, axis=-1) * n / (2 * use.sum())
            ranges.append(c[:, :, np.arange(-64, 65)])
        z = np.stack(ranges)
        valid = np.isin(np.arange(4), eligible)
        audit.append((z * valid[None, None, :, None], valid))
    y, b, p, w = np.asarray(bands).T
    edge = np.asarray(edge)
    full = np.array([r["fraction"] >= 1 - 1.0e-6 for r in q])
    ok = w >= 0

    def confusion(w, ok):
        return np.bincount(y[ok] * 4 + w[ok], minlength=16).reshape(4, 4)

    corr = np.stack([a for a, v in audit])
    v = np.stack([v for a, v in audit])
    # Treat a whole stem as one signed cluster. Compare the maximum over
    # 5 mics x 4 sensors x 129 shifts to random common stem sign flips.
    ix = clusters(q, "stem")
    block = np.stack([corr[ix == j].sum(axis=0) for j in np.unique(ix)])
    block = block / v.sum(axis=0)[None, None, None, :, None]
    signs = np.random.default_rng(358844).choice([-1.0, 1.0], size=(1999, len(block)))
    pickup = {}
    for i, name in enumerate(["full", "high"]):
        span = block[:, i]
        avg = abs(span.sum(axis=0))
        peak = avg.max()
        null = np.max(abs(signs @ span.reshape(len(block), -1)), axis=1)
        pickup[name] = dict(
            maximum=peak,
            zero=avg[:, :, 64].max(),
            peak_lag=np.unravel_index(avg.argmax(), avg.shape)[2] - 64,
            cluster_flip_p=(1 + sum(null >= peak)) / 2000,
        )
    return dict(
        registered=confusion(b, np.ones(len(y), bool)),
        registered_matches=int(sum(b == y)),
        edge_right=int(sum(edge == y)),
        edge_full_right=int(sum((edge == y) & full)),
        raw_full_right=int(sum((b == y) & full)),
        full_n=int(sum(full)),
        edge_full=confusion(edge, full),
        solo=confusion(w, ok),
        solo_n=int(ok.sum()),
        solo_right=int(sum(w == y)),
        solo_rival_on_errors=int(sum((w == p) & (p != y))),
        solo_errors=int(sum((p != y) & ok)),
        solo_target_on_errors=int(sum((p != y) & (w == y))),
        inactive_n=v.sum(axis=0),
        pickup=pickup,
    )


def crop_features(r):
    # Candidate index is the output. These negative controls can memorize
    # identities across dates but receive no poses, accelerometers or paths.
    x = r["audio"].astype(float)
    n = x.shape[1]
    core = [n, r["n_frames"]]
    features = []
    for chunk in [x, *np.array_split(x, 3, axis=1)]:
        f = fft.rfftfreq(chunk.shape[1], 1 / FS)
        bands = np.arange(0, 9201, 400)
        p = abs(fft.rfft(chunk * np.hanning(chunk.shape[1]), axis=1)) ** 2
        y = np.stack(
            [
                p[:, (f > lo) & (f <= hi)].mean(axis=1)
                for lo, hi in zip(bands, bands[1:])
            ]
        )
        features.extend(np.log(1.0e-10 + y).flatten())
        features.extend(np.log(1.0e-10 + y.sum(axis=0)))
    return core + features


def shortcuts(data, p, ix):
    ordered = [r for part in (0, 2) for r in data if r["part"] == part]
    features = np.array([crop_features(r) for r in ordered])
    truth = np.array([r["slot"] for r in ordered])
    n = len(p)
    out = {}
    for k, j in [("duration_frames", 2), ("mic_spectrum", features.shape[1])]:
        model = ExtraTreesClassifier(
            n_estimators=120,
            min_samples_leaf=6,
            max_features=0.4,
            n_jobs=1,
            random_state=4791,
        )
        model.fit(features[:-n, :j], truth[:-n])
        y = model.predict(features[-n:, :j])
        out[k] = dict(
            accuracy=np.mean(y == truth[-n:]), picks=np.bincount(y, minlength=4)
        )
    rng = np.random.default_rng(150932)
    perm = np.arange(n)
    while np.any(perm == np.arange(n)):
        perm = rng.permutation(n)
    y = truth[-n:]
    assert np.array_equal(y, [r["slot"] for r in data if r["part"] == 2])
    out["permutation"] = dict(
        same_label=int(np.sum(y == y[perm])),
        same_stem=int(np.sum(ix == ix[perm])),
        correct_donor=int(np.sum(p == y[perm])),
        correct_original=int(np.sum(p == y)),
    )
    return out


def run(root):
    data = list(stream(root, True))
    inspect(data)
    q = [r for r in data if r["part"] == 2]
    pred = read(root / "pilot/predictions.json")
    assert [r["audio"].shape[1] for r in q] == pred["lengths"]
    fingerprint = "".join(sha(r["audio"].tobytes()) for r in q)
    assert sha(fingerprint.encode()) == pred["audio_digest"]
    p = {k: np.asarray(v).argmax(axis=1) for k, v in pred["scores"].items()}
    report = {}
    for key, fn in [
        ("times", lambda: check_times(q)),
        ("fingerprints", lambda: fingerprints(data)),
        ("bodies", lambda: bodies(q, p["model"], read(root / "pilot/scores.json"))),
        ("shortcuts", lambda: shortcuts(data, p["shuffle"], clusters(q, "stem"))),
    ]:
        report[key] = fn()
        print(key, report[key], flush=True)
    assert report["shortcuts"]["permutation"]["correct_original"] == int(
        round(read(root / "pilot/scores.json")["accuracy"]["shuffle"] * len(q))
    )
    save("signals.json", report)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
