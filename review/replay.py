"""Independent BP01 spectral forecaster in NumPy. No training or project imports."""

import sys
import numpy as np
from scipy.special import expit
from scipy import fft
from panel import FS, Path, stream, read, save


def features(audio, pose, cal):
    # Gather 512-sample frames. Use an explicit time grid and linear pose interpolation.
    a = audio.astype(np.float32)
    n = a.shape[1]
    frame = np.linspace(98, n - 98, 24)[:, None] + np.arange(-256, 256)[None, :]
    pos = np.rint(frame).astype(int)
    a = a - a.mean(axis=1, keepdims=True)
    b = a[:, pos.clip(0, n - 1)] * ((pos >= 0) & (pos < n))
    freq = np.arange(7, 167)
    x = fft.rfft(b * np.hanning(512).astype(np.float32), axis=-1)[
        :, :, 7:167
    ].transpose(1, 2, 0)
    base = 0.65 * pose[:, :, 0] + 0.35 * pose[:, :, 1]
    xi = np.linspace(0, len(base) - 1, 24)
    track = np.stack(
        [
            np.interp(xi, np.arange(len(base)), col)
            for col in base.reshape(len(base), -1).T
        ],
        axis=-1,
    ).reshape(24, 4, 3)
    path = 0.6 * np.median(base, axis=0) + 0.4 * track
    delta = path[:, :, None] - np.asarray(cal["locations"])
    dist = np.linalg.norm(delta, axis=-1).clip(30)
    ticks = dist * FS / 343000 + np.asarray(cal["delays"])
    antenna = dist ** (-0.55)
    antenna /= np.linalg.norm(antenna, axis=-1, keepdims=True)
    # Store propagation vectors with negative phase and take inner products.
    steering = (
        antenna[:, None]
        * np.exp(-2j * np.pi / 512 * ticks[:, None] * freq[None, :, None, None])
    ).astype(np.complex64)
    u = x / (np.linalg.norm(x, axis=2, keepdims=True) + 1e-6)
    whiten = x / (abs(x) + 1e-6) / np.sqrt(5)
    y = (steering.conj() * u[:, :, None]).sum(axis=-1)
    ph = (steering.conj() * whiten[:, :, None]).sum(axis=-1)
    strength = abs(y) ** 2
    best = np.argsort(-strength, axis=2, kind="stable")
    other = np.where(best[:, :, :1] == np.arange(4), best[:, :, 1:2], best[:, :, :1])
    v = np.take_along_axis(y, other, axis=2)
    h = np.take_along_axis(steering, other[..., None], axis=2)
    rho = (steering.conj() * h).sum(axis=-1)
    null = (abs(y - rho * v) ** 2) / (1.06 - abs(rho) ** 2)
    level = np.log(np.sqrt((abs(x) ** 2).mean(axis=-1)) + 1e-5)
    level = level - level.mean()
    level = np.broadcast_to(level[..., None], strength.shape)
    m = np.stack(
        [
            4 * strength - 0.8,
            4 * null - 0.8,
            4 * abs(ph) ** 2 - 0.8,
            4 * (strength - abs(v) ** 2),
            4 * (null - null.mean(axis=2, keepdims=True)),
            4 * abs(rho) ** 2 - 0.8,
            level,
            level - level.mean(axis=0, keepdims=True),
        ],
        axis=-1,
    )
    return (
        m.reshape(24, 32, 5, 4, 8).mean(axis=2).transpose(2, 0, 1, 3).astype(np.float32)
    )


def apply(weights, x):
    def layer(x, key, stride=1):
        w = weights[key + ".0.weight"]
        bn = lambda s: weights[key + ".1." + s]
        scale = bn("weight") / np.sqrt(bn("running_var") + 1.0e-5)
        offset = bn("bias") - scale * bn("running_mean")
        a = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
        window = np.lib.stride_tricks.sliding_window_view(a, (3, 3), axis=(1, 2))[
            :, :, ::stride
        ]
        z = window.reshape(-1, window.shape[3] * 9) @ w.reshape(len(w), -1).T
        z = z * scale + offset
        return (z * expit(z)).reshape(*window.shape[:3], -1)

    def dense(x, s):
        return x @ weights[s + ".weight"].T + weights[s + ".bias"]

    v = x.reshape(-1, 24, 32, 8)
    time = np.linspace(-1, 1, 24, dtype="f")[:, None]
    freq = np.linspace(-1, 1, 32, dtype="f")[None, :]
    grid = np.stack(np.broadcast_arrays(freq, time), axis=-1)
    v = np.concatenate([v, np.broadcast_to(grid, (*v.shape[:-1], 2))], axis=3)
    for i, stride in enumerate([1, 2, 1, 2, 2]):
        v = layer(v, "f." + str(i), stride)
    centered = v.reshape(-1, 4, *v.shape[1:])
    v = np.concatenate(
        [v, (centered - centered.mean(axis=1, keepdims=True)).reshape(v.shape)], axis=-1
    )
    for i in [0, 1, 3]:
        v = layer(v, "t." + str(i))
    h = np.concatenate(
        [
            v.mean(axis=(1, 2)),
            v.max(axis=(1, 2)),
            v[:, :6].mean(axis=(1, 2)),
            v[:, 6:-6].mean(axis=(1, 2)),
            v[:, -6:].mean(axis=(1, 2)),
        ],
        axis=-1,
    )
    y = dense(h, "score.0")
    return dense(y * expit(y), "score.3").reshape(-1, 4)


def inference(x, w):
    return np.concatenate([apply(w, x[j : j + 8]) for j in range(0, len(x), 8)])


def run(root):
    cal = read(root / "frozen/calibration.json")
    ref = read(root / "pilot/predictions.json")["scores"]
    q = [r for r in stream(root, True) if r["part"] == 2]
    y = np.array([r["slot"] for r in q])
    ok = np.array(
        [
            max(
                [
                    min(r["hi"], b) - max(r["lo"], a)
                    for c, a, b in zip(
                        r["overlap_caller_bird_colors"],
                        r["overlap_caller_onset_sec"],
                        r["overlap_caller_offset_sec"],
                    )
                    if c != r["bird_color"]
                ],
                default=-1,
            )
            > 0
            for r in q
        ]
    )
    rng = np.random.default_rng(150932)
    perm = np.arange(len(y))
    while np.any(perm == np.arange(len(y))):
        perm = rng.permutation(len(y))

    def matrices(mode):
        for i, r in enumerate(q):
            a = r["audio"]
            p = r["keypoints_3d"]
            if mode == "permute_pose":
                p = q[perm[i]]["keypoints_3d"]
            elif mode == "median_pose":
                p = np.broadcast_to(np.median(p, axis=0), p.shape)
            elif mode == "no_context":
                pad = round(0.01 * FS)
                a = a[:, pad:-pad]
            elif mode == "truncate":
                # 10ms context retained for a hypothetical onset 5ms late and offset 5ms early.
                pad = round(0.005 * FS)
                a = a[:, pad:-pad]
            yield features(a, p, cal)

    report = {}
    for mode in ["actual", "no_context", "truncate", "median_pose", "permute_pose"]:
        maps = np.stack(list(matrices(mode)))
        scores = []
        errors = {}
        for tag in ["tile", "west", "east"]:
            with np.load(
                root / ("frozen/" + tag + "/weights.npz"), allow_pickle=False
            ) as t:
                z = inference(maps, dict(t))
            scores.append(z)
            if mode == "actual":
                e = np.array(ref[tag])
                errors[tag] = dict(
                    max_logit_change=float(abs(z - e).max()),
                    decisions_changed=int(sum(z.argmax(1) != e.argmax(1))),
                )
                assert errors[tag]["decisions_changed"] == 0, errors
        m = sum(scores) / 3
        choice = m.argmax(axis=1)
        baseline = np.asarray(ref["spectral"]).argmax(axis=1)
        v = report[mode] = dict(
            hits=int((choice == y).sum()),
            positive_hits=int((choice[ok] == y[ok]).sum()),
            changes=int(sum(choice != baseline)),
            gains=int(sum((choice == y) & (baseline != y))),
            losses=int(sum((choice != y) & (baseline == y))),
        )
        if mode == "actual":
            v["replay"] = errors
            assert v["changes"] == 0
        print(mode, v, flush=True)
    save("replay.json", report)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
