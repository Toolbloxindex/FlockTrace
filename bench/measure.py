"""Two compact, caller-independent delay statistics and uncompressed reference decisions."""

import sys
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "recovery"))
from crop import HZ, samples
import meter as meter
from meter import torch

LEFT, RIGHT = np.triu_indices(5, 1)
# Same fixed nominal geometry as the public repository, in millimetres.
MIC = np.array(
    [
        [682, -1060, 775],
        [303, -1266, 775],
        [682, -1434, 775],
        [1020, -1266, 775],
        [855, -1266, 1265],
    ],
    float,
)
R = 92
LAGS = np.arange(-R, R + 1)
L = 512
T = 24
METHODS = [
    "central0",
    "central2",
    "central5",
    "central10",
    "central20",
    "median20",
    "mixed20",
    "body20",
    "nearest",
    "loudest",
]


def positions(p):
    mid = p[len(p) // 2, :, 0]
    med = np.median(p[:, :, 0], axis=0)
    mixed = np.median(0.65 * p[:, :, 0] + 0.35 * p[:, :, 1], axis=0)
    body = np.median(p.mean(axis=2), axis=0)
    return np.array([mid, med, mixed, body], float)


def acoustic(points):
    d = np.linalg.norm(points[..., None, :] - MIC, axis=-1) * (HZ / 343000.0)
    return d[..., LEFT] - d[..., RIGHT]


def full(x):
    # Reimplementation of the equations in Appendix C, separate from the incompatible driver.
    v = x.astype("d")
    v -= v.mean(-1, keepdims=True)
    s = v.std(-1, keepdims=True)
    f = np.fft.rfft(v / np.maximum(s, 1e-12), axis=-1)
    z = f[LEFT] * np.conj(f[RIGHT])
    return np.fft.irfft(z / (np.abs(z) + 1.0e-10), n=v.shape[1], axis=-1)[:, LAGS], s[
        :, 0
    ]


def ref(c, points, std):
    d = np.rint(acoustic(points)).astype(int)
    ix = d[:, :, :, None] + np.arange(-20, 21) + R
    assert ix.min() >= 0 and ix.max() <= 2 * R
    values = c[np.arange(10)[None, None, :, None], ix]
    z = []
    for a in [0, 2, 5, 10, 20]:
        z.append(
            int(values[0, :, :, 20 - a : 21 + a].max(axis=-1).sum(axis=-1).argmax())
        )
    z.extend(int(t) for t in values[1:].max(axis=-1).sum(axis=-1).argmax(axis=-1))
    dist = np.linalg.norm(points[0, :, None] - MIC[None], axis=-1)
    z.append(int(dist.min(axis=-1).argmin()))
    z.append(int(dist[:, int(std.argmax())].argmin()))
    assert len(z) == len(METHODS)
    return z


def compress(v):
    scale = np.maximum(1.0e-8, np.abs(v).max(axis=-1)).astype("f") / 127.0
    z = np.rint(v / scale[..., None]).clip(-127, 127).astype(np.int8)
    assert np.max(np.abs(v / scale[..., None] - z)) <= 0.501
    return z, scale


def expand(packet):
    return packet["q"].astype("f") * packet["s"][..., None]


@torch.no_grad()
def masked(xs, device):
    # Gather short-time spectra at 24 relative positions, including both released margins.
    n = len(xs)
    x = np.zeros((n, 5, max(y.shape[1] for y in xs) + L), dtype="f")
    windows = []
    for i, y in enumerate(xs):
        m = y.shape[1]
        x[i, :, L // 2 : m + L // 2] = y - y.mean(-1, keepdims=True)
        windows.append(
            np.rint(np.linspace(98, m - 98, T)).astype(int)[:, None] + np.arange(L)
        )
    raw = torch.as_tensor(x, device=device)
    index = torch.as_tensor(np.array(windows), device=device)
    frame = torch.gather(raw, 2, index.view(n, 1, T * L).expand(n, 5, T * L)).view(
        n, 5, T, L
    )
    w = torch.hann_window(L, periodic=False, device=device)
    s = torch.fft.rfft(w * frame, dim=-1)
    a = s.abs()
    u = s / (a + 1.0e-6 * a.amax(dim=(1, 2, 3), keepdim=True) + 1.0e-10)
    take = torch.as_tensor(LEFT, device=device)
    other = torch.as_tensor(RIGHT, device=device)
    freq = torch.fft.rfftfreq(L, d=1 / HZ, device=device)
    band = ((freq >= 375) & (freq <= 9200)).float()
    # Linearity of inverse FFT permits averaging cross-spectra before the transform.
    c = (u[:, take] * u[:, other].conj()).mean(dim=2)
    result = torch.fft.irfft(c * band, n=L, dim=-1)[
        :, :, torch.as_tensor(LAGS, device=device)
    ]
    level = torch.log(1.0e-6 + (a.square() * band).mean(-1).sqrt())
    level -= level.mean(dim=1, keepdim=True)
    return result.cpu().numpy(), level.cpu().numpy()


def packet(windows, device):
    # Each row carries the recording index, cropped microphones, poses and long-window length.
    idx = []
    raw = []
    pred = []
    powers = []
    counts = []
    digests = []
    audio = []
    for j, x, p, length in windows:
        assert (
            x.dtype == np.float32
            and x.shape[0] == 5
            and len(p) > 0
            and p.shape[1] in (3, 4)
        )
        assert np.isfinite(p).all()
        c, sd = full(x)
        raw.append(c)
        powers.append(sd)
        audio.append(x)
        pred.append(ref(c, positions(p), sd))
        idx.append(j)
        counts.append((x.shape[1], length))
        digests.append(np.frombuffer(bytes.fromhex(samples(x)), dtype=np.uint8))
    soft = []
    levels = []
    for i in range(0, len(audio), 32):
        a, b = masked(audio[i : i + 32], device)
        soft.append(a)
        levels.append(b)
    q, s = compress(np.stack([np.array(raw), np.concatenate(soft)], axis=1))
    return dict(
        ids=np.array(idx, np.int32),
        ref=np.array(pred, np.uint8),
        n=np.array(counts, np.int32),
        digest=np.stack(digests),
        q=q,
        s=s,
        level=np.concatenate(levels).astype("f2"),
        rms=np.array(powers, "f"),
    )


def validate(d, lo, hi):
    n = hi - lo
    assert 1 <= n <= 150 and np.array_equal(d["ids"], np.arange(lo, hi))
    layout = dict(
        ids=("i4", (n,)),
        ref=("u1", (n, 10)),
        n=("i4", (n, 2)),
        digest=("u1", (n, 32)),
        q=("i1", (n, 2, 10, 2 * R + 1)),
        s=("f4", (n, 2, 10)),
        level=("f2", (n, 5, T)),
        rms=("f4", (n, 5)),
    )
    assert set(d) == set(layout)
    for k, (dtype, shape) in layout.items():
        v = d[k]
        assert v.dtype == np.dtype(dtype) and v.shape == shape and np.isfinite(v).all()
    assert np.all(d["s"] > 0) and np.all(d["ref"] < 4) and np.all(d["n"][:, 0] > 512)
    assert np.all(d["n"][:, 0] < d["n"][:, 1]) and np.all(d["n"][:, 1] < 130000)
    assert np.all(d["q"] != -128) and np.all(d["rms"] >= 0)
    return d
