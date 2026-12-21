"""Alignment is permitted only to prepare labels or grade already completed forecasts."""

import numpy as np
from field import HZ, read, ROOT
from split import select, decode


def snippets(part, items):
    active = {
        p.replace("_p2000.wav", "_p10.wav"): (j, start, end)
        for j, p, start, end in items
    }
    out = {}
    for r in select(
        part, ["audio", "audio_path", "event_onset_sec", "event_offset_sec"]
    ):
        if r["audio_path"] in active:
            j, s, e = active[r["audio_path"]]
            assert s == r["event_onset_sec"] and e == r["event_offset_sec"]
            out[j] = (decode(r["audio"]), s)
    assert len(out) == len(items)
    return out


def clock(x, short, start):
    # The long release normally starts two seconds before the focal onset.
    # Require exact multichannel alignment before trusting adjacent times.
    origin = int(round((min(2, start) - 0.010) * HZ))
    for k in [origin, round(1.99 * HZ), (x.shape[1] - short.shape[1]) // 2]:
        for j in [0, -1, 1, -2, 2, -3, 3]:
            q = k + j
            if q >= 0 and np.array_equal(x[:, q : q + short.shape[1]], short):
                return q / HZ + 0.010
    where = x[1].tobytes().find(short[1].tobytes())
    assert where >= 0 and where % 4 == 0, (x.shape, short.shape, start)
    q = where // 4
    assert np.array_equal(x[:, q : q + short.shape[1]], short)
    return q / HZ + 0.010
