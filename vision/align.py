"""Source-specific check of the camera coordinate system with no caller information."""

import numpy as np
from scipy import ndimage as ndi
from frames import decode

VIEWS = ("top", "back")
CORNERS = {"top": (994, 724, 2976, 2016), "back": (994, 0, 2976, 724)}
S = 8


def gray(a):
    assert a.shape == (2016, 2976, 3) and a.dtype == np.uint8
    # Mean channel intensity, averaged on a regular 8-pixel grid.
    return np.rint(
        a.reshape(2016 // S, S, 2976 // S, S, 3).mean(axis=(1, 3, 4))
    ).astype(np.uint8)


def observe(item, points):
    # Decode once, keep the central time point. Record video/metadata frame counts separately.
    known = item["n_frames"]
    frames = []
    for im in decode(item):
        frames.append(gray(im))
        if len(frames) > 64:
            raise ValueError("frame bound")
    n = len(frames)
    assert 1 <= n <= known and all(x.shape[0] == known for x in points)
    selected = np.arange(n) if n <= 8 else np.rint(np.linspace(0, n - 1, 8)).astype(int)
    # Choose the selected frame nearest the middle. Break ties with the earlier index.
    i = int(np.argmin(np.abs(selected - (n - 1) / 2)))
    return frames[selected[i]], dict(
        frame=int(selected[i]), actual=n, slot=i, selected=selected.tolist()
    )


def square(q, width, height):
    # Independent algebra for the bounding-square prescription. Clip each edge
    # to the subimage and reject sides under 2 pixels before integer conversion.
    valid = q[np.isfinite(q).all(1)].astype(float)
    if len(valid) == 0:
        return None
    low = valid.min(0)
    high = valid.max(0)
    mid = (low + high) * 0.5
    radius = max(float((high - low).max()) * 0.5 + 28.0, 28.0)
    p = np.maximum(mid - radius, 0)
    r = np.minimum(mid + radius, [width, height])
    if (r - p).min() < 2:
        return None
    return tuple(map(int, [*p, *r]))


def crop(q, info, v, local):
    x, y, x1, y1 = CORNERS[v]
    p = q[info["selected"]].copy()
    if not local:
        p -= np.array([x, y], dtype=p.dtype)
    i = info["slot"]
    candidates = [square(a, x1 - x, y1 - y) for a in p]
    ok = [j for j, t in enumerate(candidates) if t is not None]
    if ok:
        z = min(ok, key=lambda j: (abs(j - i), j))
        a, b, c, d = candidates[z]
        return [a + x, b + y, c + x, d + y], ("direct" if z == i else "borrowed")
    return [x, y, x1, y1], "whole"


def salience(frames):
    f = np.array(frames, dtype="f")
    z = np.clip(np.abs(f - np.median(f, axis=0)), 0, 75)
    # A small blur suppresses isolated pixel changes or compression edges.
    return ndi.gaussian_filter(z, sigma=(0, 1.3, 1.3))


def response(activity, r):
    a, b, c, d = map(float, r)

    # Central half of the box on each axis. At least one nearest grid cell.
    def span(i, j, limit):
        p = int((3 * i + j) / 4 / S)
        q = int(np.ceil((3 * j + i) / 4 / S))
        return slice(max(0, min(limit - 1, p)), max(p + 1, min(q, limit)))

    region = activity[:, span(b, d, activity.shape[1]), span(a, c, activity.shape[2])]
    assert region.size > 0
    return region.mean((1, 2), dtype="d")


def ranks(x):
    delta = x[None, :] - x[:, None]
    return np.mean(np.sign(-delta), axis=1) * len(x) / (len(x) - 1) * 0.5 + 0.5


def registered(activity, markers):
    # A single unconstrained translation at camera scale. The full image is the canvas.
    # Accumulate centered motion evidence at each possible offset. Nothing outside contributes.
    n, h, w = activity.shape
    signal = activity.astype(float) - activity.mean(0, dtype=float)
    impulse = np.zeros_like(signal)
    for i, points in enumerate(markers):
        for x, y in points:
            u = int(np.floor(x / S))
            v = int(np.floor(y / S))
            if 0 <= u < w and 0 <= v < h:
                impulse[i, v, u] += 1
    fft = lambda a: np.fft.rfft2(a, s=(2 * h, 2 * w), axes=(-2, -1))
    v = np.fft.irfft2((fft(signal) * fft(impulse).conj()).sum(0), s=(2 * h, 2 * w))
    img = np.fft.fftshift(v) / impulse.sum()
    iy, ix = np.unravel_index(img.argmax(), img.shape)
    return dict(
        x=int((ix - w) * S),
        y=int((iy - h) * S),
        peak=float(img[iy, ix]),
        zero=float(img[h, w]),
    )


def day(items, tracks, keep=False):
    assert len(items) == 12 and len({d["video_stem"] for d in items}) == 12
    pics = []
    info = []
    for d in items:
        im, meta = observe(d, tracks[d["video_path"]])
        pics.append(im)
        info.append(meta)
    active = salience(pics)
    out = {}
    for vi, v in enumerate(VIEWS):
        all_points = [tracks[d["video_path"]][vi] for d in items]
        spots = np.array([p[info[i]["frame"], :, 2] for i, p in enumerate(all_points)])
        offset = registered(active, spots)
        rows = []
        for i, p in enumerate(all_points):
            bundles = []
            for j in range(p.shape[1]):
                pair = {}
                for name, local in [("subtract", False), ("local", True)]:
                    roi, case = crop(p[:, j], info[i], v, local)
                    vals = response(active, roi)
                    pair[name] = dict(box=roi, case=case, scores=vals.round(7).tolist())
                bundles.append(pair)
            rows.append(bundles)
        out[v] = dict(translation=offset, rows=rows)
    return dict(source=[a["video_stem"] for a in items], info=info, views=out)


def fixture():
    rng = np.random.default_rng(1082)
    a = np.full((12, 252, 372), 100, dtype="f")
    markers = []
    for im in a:
        q = rng.integers([20, 12], [220, 130], size=(4, 2))
        markers.append(q * S + 3)
        for u, v in q:
            im[v + 91, u + 125] = 10
    fit = registered(salience(a), np.array(markers))
    assert (fit["x"], fit["y"]) == (1000, 728)
    assert np.allclose(ranks(np.array([1.0, 2.0, 3.0, 4.0])), [0, 1 / 3, 2 / 3, 1])
    assert np.allclose(ranks(np.zeros(12)), 0.5)
    print("Synthetic registration, ranks and ties checked")
