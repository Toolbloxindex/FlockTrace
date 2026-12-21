"""Translate published event times into precise bounds inside the padded waveform."""

import numpy as np

HZ = 24414.0625


def span(onset, offset, n):
    # The event grid is in milliseconds. Use float64 seconds prior to adding the padding.
    a = round(float(onset), 3)
    b = round(float(offset), 3)
    if (
        max(abs(a - onset), abs(b - offset)) > 0.00002
        or not 0.01 <= a < b
        or b - a > 1
        or not 0 < n < 130000
    ):
        raise ValueError("unsupported event timing")
    first = int(max(0.0, a - 2.0) * HZ)
    left = int((a - 0.010) * HZ) - first
    requested = int((b + 0.010) * HZ) - first
    right = min(requested, n)
    if not (
        0 <= left
        and left + 512 < right
        and right - left < 20000
        and requested <= n + 300
    ):
        raise ValueError("unsupported edge or missing samples")
    return left, right


def crop(x, onset, offset):
    assert x.ndim == 2 and x.shape[0] == 5 and x.dtype == np.float32
    i, j = span(onset, offset, x.shape[1])
    y = x[:, i:j].copy()
    assert y.shape == (5, j - i) and np.isfinite(y).all()
    return y


def naive(x, a, b):
    # Direct conversion of the released float32 second count to sample bounds.
    q = round(min(float(a), 2) * HZ)
    s = q - round(0.010 * HZ)
    e = q + round((float(b) - float(a) + 0.010) * HZ)
    return x[:, s:e]


def samples(y):
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(y, dtype="<f4").tobytes()).hexdigest()
