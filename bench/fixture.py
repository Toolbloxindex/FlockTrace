"""Check delays, units, sign, temporal compression and repeatability on synthetic recordings."""

import io
import numpy as np
from measure import (
    LEFT,
    RIGHT,
    full,
    masked,
    expand,
    ref,
    positions,
    packet,
    validate,
    MIC,
    LAGS,
    L,
    T,
    HZ,
)


def fixture(n=26):
    rng = np.random.default_rng(202637)
    batch = []
    for j in range(n):
        pos = np.array(
            [
                [270.0, -1350.0, 410.0],
                [1000.0, -1410.0, 525.0],
                [675.0, -1050.0, 265.0],
                [845.0, -1105.0, 285.0],
            ]
        )[: 3 + j % 2]
        q = pos[j % len(pos)]
        delays = np.rint(np.linalg.norm(MIC - q, axis=1) * HZ / 343000).astype(int)
        x = rng.normal(size=1901 + (j * 239) % 12500).astype("f")
        data = np.array([np.roll(x, k) for k in delays])
        pose = (
            np.broadcast_to(pos[None, :, None, :], (4, len(pos), 5, 3))
            .copy()
            .astype("f")
        )
        v, sd = full(data)
        assert ref(v, positions(pose), sd)[1] == j % len(pos)
        batch.append((j, data, pose, len(x) + 64000))
    return batch


def check():
    batch = fixture(150)
    d = validate(packet(batch, "cpu"), 0, len(batch))
    for j, x, _, _ in batch[::17]:
        # Independent direct average of per-frame inverse FFTs.
        m = x.shape[1]
        ii = np.rint(np.linspace(98, m - 98, T)).astype(int)[:, None] + np.arange(L)
        y = np.pad(x - x.mean(1, keepdims=True), ((0, 0), (L // 2, L // 2)))[:, ii]
        z = np.fft.rfft(y * np.hanning(L), axis=-1)
        u = z / (np.abs(z) + np.abs(z).max() * 1e-6 + 1e-10)
        freq = np.fft.rfftfreq(L, 1 / HZ)
        v = np.fft.irfft(
            u[LEFT] * u[RIGHT].conj() * ((freq >= 375) & (freq <= 9200)), axis=-1
        ).mean(1)[:, LAGS]
        a, _ = masked([x], "cpu")
        np.testing.assert_allclose(v, a[0], rtol=0, atol=2e-6)
        np.testing.assert_allclose(expand(d)[j, 1], a[0], rtol=0, atol=0.0032)
    f = io.BytesIO()
    np.savez_compressed(f, **d)
    assert len(f.getvalue()) < 740000
    print(len(batch), len(f.getvalue()), "synthetic events and packet length")
    for k, v in d.items():
        assert np.isfinite(v).all()
    print("Independent spectral and delay checks passed")


if __name__ == "__main__":
    check()
