"""Independent transforms of the five microphones and candidate positions."""

import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter1d
from inputs import FS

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


def extract(audio, kp, cal, tree=False, trace=None):
    n = len(kp[0])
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
    ).T.reshape(24, n, 3)
    path = 0.4 * track.transpose(1, 0, 2) + 0.6 * center[:, None]
    separation = norm(path[:, :, None, :] - np.array(cal["locations"]))
    nominal = norm(path[:, :, None, :] - LOC)

    def relative(d, e=0):
        c = d * FS / 343000 + e
        return c[:, :, pairs[0]] - c[:, :, pairs[1]]

    delays = relative(separation, cal["delays"])
    x = demean(audio)
    times = np.linspace(98, x.shape[1] - 98, 24)
    i = np.rint(times[:, None] + np.arange(-256, 256)).astype(int)
    padded = np.pad(x, ((0, 0), (256, 256)))
    spec = fft.rfft(padded[:, i + 256] * np.hanning(512).astype("f")).transpose(1, 0, 2)
    f = fft.rfftfreq(512, 1 / FS)
    broad = (f >= 375) & (f <= 9200)
    amp = abs(spec)
    u = spec / (amp + 1.0e-6 * amp.max() + 1.0e-10)
    cross = u[:, pairs[0]] * u[:, pairs[1]].conj()
    raw = fft.irfft(cross * broad)[:, :, np.arange(-112, 113)]
    low = fft.irfft(cross * (broad & (f <= 3350)))[:, :, np.arange(-112, 113)]

    def at(v, d):
        k = (d[..., None] + np.arange(-7, 8) + 112).clip(0, 223.99)
        a = k.astype(int)
        t = np.arange(24)[None, :, None, None]
        j = np.arange(10)[None, None, :, None]
        return (v[t, j, a] + (v[t, j, a + 1] - v[t, j, a]) * (k - a)).astype("f")

    soft = gaussian_filter1d(raw, 3, axis=-1)
    direct = np.array(
        [
            at(c, d)[:, :, :, 7]
            for c, d in [
                (raw, relative(nominal)),
                (soft, relative(nominal)),
                (soft, relative(nominal, cal["offsets"])),
                (soft, delays),
            ]
        ]
    )
    profiles = direct.mean(axis=-1)
    z = np.stack([at(raw, delays), at(low, delays)], axis=2)
    avg = z.mean(axis=3)
    deviation = np.sqrt((z * z).mean(axis=3) + 1.0e-6)
    patches = np.concatenate(
        [10 * z.reshape(n, 24, 20, 15), 25 * avg, 12 * deviation], axis=2
    )
    level = np.log(np.sqrt((amp[:, :, broad] ** 2).mean(axis=2)) + 1.0e-6)
    level -= level.mean()
    ld = np.log(separation.clip(10))
    if tree:
        return geo.astype("f"), z, demean(level + ld), direct.mean(axis=(2, 3)).T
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
    spec = spec[:, :, 7:167].transpose(0, 2, 1)
    d = separation.transpose(1, 0, 2).clip(30)
    ticks = d * FS / 343000 + np.asarray(cal["delays"])
    antenna = d ** (-0.55)
    antenna /= norm(antenna)[..., None]
    steering = (
        antenna[:, None]
        * np.exp(
            -2j * np.pi / 512 * ticks[:, None] * np.arange(7, 167)[None, :, None, None]
        )
    ).astype(np.complex64)
    u = spec / (norm(spec)[..., None] + 1.0e-6)
    whiten = spec / (abs(spec) + 1.0e-6) / np.sqrt(5)
    y = (steering.conj() * u[:, :, None]).sum(axis=-1)
    ph = (steering.conj() * whiten[:, :, None]).sum(axis=-1)
    if trace is not None and trace.get("matrix"):
        y = (steering.conj() @ u[..., None])[..., 0]
        ph = (steering.conj() @ whiten.astype("complex64")[..., None])[..., 0]
    strength = abs(y) ** 2
    best = np.argsort(-strength, axis=2, kind="stable")
    other = np.where(best[:, :, :1] == np.arange(n), best[:, :, 1:2], best[:, :, :1])
    if trace is not None:
        trace.update(strength=strength, other=other)
    v = np.take_along_axis(y, other, axis=2)
    h = np.take_along_axis(steering, other[..., None], axis=2)
    rho = (steering.conj() * h).sum(axis=-1)
    null = (abs(y - rho * v) ** 2) / (1.06 - abs(rho) ** 2)
    level = np.log(np.sqrt((abs(spec) ** 2).mean(axis=-1)) + 1.0e-5)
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
    maps = m.reshape(24, 32, 5, n, 8).mean(axis=2).transpose(2, 0, 1, 3)
    return (
        patches.transpose(0, 1, 3, 2),
        aux.astype("f"),
        geo.astype("f"),
        maps.astype("f"),
        profiles,
        times / FS - 0.01,
    )
