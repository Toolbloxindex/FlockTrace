"""Fixed color contrast at a backpack landmark, with no identity labels."""

import numpy as np
from pick import PROJECT, MAN, HERE
from frames import read, sha, decode, poses, save

OFF = np.array([994, 724])


def opponent(rgb):
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    return np.stack(
        (
            r - np.maximum(g, b),
            b - np.maximum(r, g),
            np.minimum(r, g) - b - 0.5 * np.abs(r - g),
        ),
        axis=-1,
    )


_GRID = np.arange(-44, 45)
_D2 = _GRID[None, :] ** 2 + _GRID[:, None] ** 2
_INSIDE = _D2 <= 18 * 18
_RING = (_D2 >= 30**2) & (_D2 <= 44**2)


def contrast(rgb, center):
    x, y = map(int, np.rint(center + OFF))
    # Handle a border by extending its closest camera pixel.
    col = np.clip(x + _GRID, 994, 2975)
    row = np.clip(y + _GRID, 724, 2015)
    z = opponent(rgb[row[:, None], col[None, :]])
    # Mean of the 64 most chromatic pixels, about 6.3% of the central disc.
    return np.partition(z[_INSIDE], -64, axis=0)[-64:].mean(0) - np.median(
        z[_RING], axis=0
    )


def measure(image, tr):
    return [
        dict(mark=contrast(image, t[2]).tolist(), beak=contrast(image, t[0]).tolist())
        for t in tr
    ]


def run(rows):
    by = poses([d["video_path"] for d in rows])
    out = []
    for d in rows:
        path = d["video_path"]
        n = d["n_frames"]
        track = by[path][0]
        j = n // 2
        image = next(v for i, v in enumerate(decode(d)) if i == j)
        assert image.shape == (2016, 2976, 3)
        out.append(
            dict(
                path=path,
                day=d["date"],
                stem=d["video_stem"],
                frame=j,
                k=d["k"],
                signals=measure(image, track[j]),
            )
        )
    return out


def deltas(r, part):
    a = np.array([q[part] for q in r["signals"]])
    out = {}
    if r["k"] != 5:
        out["red"] = float(a[0, 0] - a[-1, 0])
        out["blue"] = float(a[-1, 1] - a[0, 1])
    else:
        out["yellow"] = float(a[3, 2] - a[2, 2])
        out["red"] = float(a[1, 0] - a[3, 0])
    return out
