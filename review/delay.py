"""Independent BP01 delay-net replay. Pair with replay.json for a joint top-one check."""

import sys
import numpy as np
from scipy import fft
from scipy.special import expit
from scipy.ndimage import gaussian_filter1d
from panel import Path, FS, stream, read, save

LOC = np.array(
    [
        [682, -1060, 775],
        [303, -1266, 775],
        [682, -1434, 775],
        [1020, -1266, 775],
        [855, -1266, 1265],
    ],
    float,
)
pairs = np.triu_indices(5, 1)
norm = lambda x: np.linalg.norm(x, axis=-1)
demean = lambda x: x - x.mean(axis=-1, keepdims=True)


def extract(r, cal):
    kp = r["keypoints_3d"]
    source = 0.65 * kp[:, :, 0] + 0.35 * kp[:, :, 1]
    center = np.median(source, axis=0)
    turning = kp[:, :, 0] - kp[:, :, 1]
    direction = turning.mean(axis=0)
    direction /= norm(direction).clip(1)[:, None]
    steps = norm(np.diff(kp, axis=0))
    dist = norm(LOC - center[:, None]).clip(8)
    bearing = np.einsum("ijk,ik->ij", LOC - center[:, None], direction) / dist
    geo = np.column_stack(
        [
            (center - [600, -1250, 520]) / 300,
            direction,
            np.log(dist / 500),
            bearing,
            np.log1p(steps.mean(axis=0)),
            np.log1p(steps.max(axis=0)),
            norm(turning).mean(axis=0) / 20,
            norm(turning).std(axis=0) / 5,
        ]
    )
    grid = np.linspace(0, len(source) - 1, 24)
    track = np.array(
        [
            np.interp(grid, np.arange(len(source)), v)
            for v in source.reshape(len(source), -1).T
        ]
    ).T.reshape(24, 4, 3)
    path = 0.4 * track.transpose(1, 0, 2) + 0.6 * center[:, None]
    separation = norm(path[:, :, None, :] - np.array(cal["locations"]))
    nominal = norm(path[:, :, None, :] - LOC)

    def relative(d, e=0):
        c = d * FS / 343000 + e
        return c[:, :, pairs[0]] - c[:, :, pairs[1]]

    delays = relative(separation, cal["delays"])
    x = demean(r["audio"])
    i = np.rint(
        np.linspace(98, x.shape[1] - 98, 24)[:, None] + np.arange(-256, 256)[None, :]
    ).astype(int)
    padded = np.pad(x, ((0, 0), (256, 256)))
    spec = fft.rfft(padded[:, i + 256] * np.hanning(512).astype("f")).transpose(1, 0, 2)
    f = fft.rfftfreq(512, 1 / FS)
    broad = (f >= 375) & (f <= 9200)
    amp = abs(spec)
    u = spec / (amp + 1.0e-6 * amp.max() + 1.0e-10)
    cross = u[:, pairs[0]] * u[:, pairs[1]].conj()
    # Correlation bank indexed by time, pair and integer lag.
    raw = fft.irfft(cross * broad)[:, :, np.arange(-112, 113)]
    low = fft.irfft(cross * (broad & (f <= 3350)))[:, :, np.arange(-112, 113)]

    def at(v, d):
        k = (d[..., None] + np.arange(-7, 8) + 112).clip(0, 223.99)
        a = k.astype(int)
        t = np.arange(24)[None, :, None, None]
        j = np.arange(10)[None, None, :, None]
        return (v[t, j, a] + (v[t, j, a + 1] - v[t, j, a]) * (k - a)).astype("f")

    soft = gaussian_filter1d(raw, 3, axis=-1)
    raw_pred = np.array(
        [
            at(c, d)[:, :, :, 7].mean(axis=(1, 2))
            for c, d in [
                (raw, relative(nominal)),
                (soft, relative(nominal)),
                (soft, relative(nominal, cal["offsets"])),
                (soft, delays),
            ]
        ]
    )
    z = np.stack([at(raw, delays), at(low, delays)], axis=2)
    avg = z.mean(axis=3)
    deviation = np.sqrt((z * z).mean(axis=3) + 1.0e-6)
    patches = np.concatenate(
        [10 * z.reshape(4, 24, 20, 15), 25 * avg, 12 * deviation], axis=2
    )
    level = np.log(np.sqrt((amp[:, :, broad] ** 2).mean(axis=2)) + 1.0e-6)
    level -= level.mean()
    ld = np.log(separation.clip(10))
    movement = norm(np.diff(path, axis=1, prepend=path[:, :1])).clip(0, 35)
    aux = np.concatenate(
        [
            demean(level + ld),
            np.broadcast_to(level, ld.shape),
            demean(ld),
            delays / 35,
            (path - np.median(path, axis=1, keepdims=True)).clip(-50, 50) / 10,
            movement[..., None] / 5,
        ],
        axis=2,
    )
    return patches.transpose(0, 1, 3, 2), aux.astype("f"), geo.astype("f"), raw_pred


def forward(w, x, aux, geo):
    def stage(v, key, stride=1):
        a = w[key + ".0.weight"]
        ndim = a.ndim - 2
        pad = [(0, 0)] + [(s // 2, s // 2) for s in a.shape[2:]] + [(0, 0)]
        z = np.lib.stride_tricks.sliding_window_view(
            np.pad(v, pad), a.shape[2:], axis=tuple(range(1, ndim + 1))
        )
        if ndim == 2:
            z = z[:, :, ::stride]
        t = z.reshape(-1, a[0].size) @ a.reshape(len(a), -1).T
        bn = lambda s: w[key + ".1." + s]
        scale = bn("weight") / np.sqrt(bn("running_var") + 1.0e-5)
        t = (t - bn("running_mean")) * scale + bn("bias")
        return (t * expit(t)).reshape(*z.shape[: ndim + 1], len(a))

    for j in range(4):
        x = stage(x, "beam." + str(j), 1 if j == 0 else 2)
    x = x.transpose(0, 1, 3, 2).reshape(len(x), 24, -1)
    t = np.linspace(-1, 1, 24, dtype="f")
    phase = np.stack([t, abs(t), np.cos(t * 3.14), np.sin(t * 3.14)], axis=-1)
    v = np.concatenate(
        [x, stage(aux, "cue"), np.broadcast_to(phase, (len(x), 24, 4))], axis=2
    )
    v = stage(stage(v, "time.0"), "time.1")
    q = v.reshape(-1, 4, 24, v.shape[-1])
    v = np.concatenate(
        [v, (q - q.mean(axis=1, keepdims=True)).reshape(v.shape)], axis=2
    )
    for j in range(3):
        v = stage(v, "compete." + str(j))
    parts = [
        v.mean(axis=1),
        v.max(axis=1),
        v[:, :6].mean(axis=1),
        v[:, 6:-6].mean(axis=1),
        v[:, -6:].mean(axis=1),
    ]
    if w["final.0.weight"].shape[1] > 160:
        parts.append(geo.clip(-4, 4))
    t = np.concatenate(parts, axis=1) @ w["final.0.weight"].T + w["final.0.bias"]
    y = (t * expit(t)) @ w["final.3.weight"].T + w["final.3.bias"]
    return y.reshape(-1, 4)


def run(root):
    cal = read(root / "frozen/calibration.json")
    ref = {
        k: np.asarray(v)
        for k, v in read(root / "pilot/predictions.json")["scores"].items()
    }
    q = [r for r in stream(root, True) if r["part"] == 2]
    items = [extract(r, cal) for r in q]
    x, aux, geo = [np.concatenate(v) for v in list(zip(*items))[:3]]
    raw = np.array([v[3] for v in items])

    def check(y, key):
        diff = float(np.max(abs(y - ref[key])))
        disagree = int(np.sum(y.argmax(axis=1) != ref[key].argmax(axis=1)))
        assert disagree == 0, (key, diff, disagree)
        return dict(disagree=disagree, max_abs=diff)

    report = {
        k: check(raw[:, i], k)
        for i, k in enumerate(["phat", "soft", "latency", "fitted"])
    }
    vals = []
    for tag in ["first", "direct", "replica"]:
        with np.load(
            root / ("frozen/" + tag + "/weights.npz"), allow_pickle=False
        ) as t:
            w = dict(t)
        z = np.concatenate(
            [
                forward(w, x[j : j + 32], aux[j : j + 32], geo[j : j + 32])
                for j in range(0, len(x), 32)
            ]
        )
        vals.append(z)
        report[tag] = check(z, tag)
    report["arrival"] = check(sum(vals) / 3, "arrival")
    prev = read(Path("replay.json"))["actual"]["replay"]
    reference_mean = sum(ref[k] for k in ("tile", "west", "east")) / 3
    spectral_error = max(q["max_logit_change"] for q in prev.values())
    spectral_error += float(abs(ref["spectral"] - reference_mean).max())
    bound = (report["arrival"]["max_abs"] + 2 * spectral_error) / 3
    stored = (ref["arrival"] + 2 * ref["spectral"]) / 3
    bound += float(np.max(abs(stored - ref["model"]))) + 2.0e-6  # extra numerical slack
    gaps = np.diff(np.sort(ref["model"], axis=1)[:, -2:], axis=1)
    report["joint"] = dict(
        error_bound=bound,
        min_winning_gap=gaps.min(),
        unresolved=int(sum(gaps.ravel() <= 2 * bound)),
    )
    assert report["joint"]["unresolved"] == 0
    print(report)
    save("delay.json", report)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
