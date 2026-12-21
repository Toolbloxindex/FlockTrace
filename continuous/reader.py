"""Read the four visible backpacks. Evaluation and radio processing live elsewhere."""

from pathlib import Path
import numpy as np
from camera import (
    H,
    W,
    pix_to_local,
    local_to_pix,
    STORE,
    images,
    points,
    PROJECT,
    HERE,
    sha,
    read,
    save,
)
from landmark import torch, F, load_net, decode, gray_decode
from train_camera import FITS, STEPS, sources

WEIGHTS = HERE / "detector"


def readers(folder=WEIGHTS, device="cpu"):
    meta = read(folder / "training.json")
    assert set(meta["models"]) == set(FITS) and meta["sources"] == sources()
    models = {}
    for tag, (gray, seed) in FITS.items():
        p = folder / (tag + ".npz")
        r = meta["models"][tag]
        assert (
            r["sha256"] == sha(p.read_bytes())
            and r["steps"] == STEPS
            and r["seed"] == seed
            and r["gray"] == gray
        )
        models[tag] = load_net(p, device, gray)
    return models


def alternative(u, xy):
    # Exclude a 48-native-pixel disk around each peak before choosing the runner-up.
    k = u[:, 5:]
    x = torch.arange(k.shape[-1], device=k.device) * 2
    y = torch.arange(k.shape[-2], device=k.device) * 2
    d = (x - xy[..., 0, None, None]).square() + (
        y[:, None] - xy[..., 1, None, None]
    ).square()
    return torch.where(d > 144, k, -1e8).flatten(2).amax(2)


@torch.no_grad()
def extract(nets, x):
    color = nets["color1"](x)
    other = nets["color2"](x)
    hue = (color + other) * 0.5
    xy, peak = decode(hue)
    diff = peak - alternative(hue, xy)
    separate = (
        torch.linalg.vector_norm(decode(color)[0] - decode(other)[0], dim=-1) * 4.0
    )
    c = nets["gray"](x)
    gxy, gpeak = gray_decode(c)
    shadow = nets["shade"](x)
    where, conf = decode(shadow)
    # Collect local identity scores from luma alone at the two sets of candidate locations.
    ans = dict(
        color=xy,
        gray=gxy,
        shade=where,
        cpeak=peak,
        glevel=gpeak,
        secondary=diff,
        viewgap=separate,
        luma_peak=conf,
    )
    d = F.max_pool2d(shadow[:, 5:], 5, 1, 2).flatten(2)
    for name, q in [("color", xy), ("gray", gxy)]:
        point = (q * 0.5).round().long()
        loc = point[:, :, 1].clamp(0, shadow.shape[-2] - 1) * shadow.shape[-1] + point[
            :, :, 0
        ].clamp(0, shadow.shape[-1] - 1)
        ans["luma_" + name] = torch.gather(d, 2, loc[:, None].expand(-1, 4, 4))
    return {k: v.cpu().numpy() for k, v in ans.items()}


def scan(nets, frames, device, batch=10):
    results = []
    for j in range(0, len(frames), batch):
        v = torch.as_tensor(frames[j : j + batch], device=device).float()
        results.append(extract(nets, v))
    m = {k: np.concatenate([q[k] for q in results]) for k in results[0]}
    for k in ("color", "gray", "shade"):
        m[k] = pix_to_local(m[k]).astype("f")
    assert all(np.isfinite(v).all() for v in m.values())
    return m


def forecast(samples, folder=WEIGHTS, device="cpu"):
    model = readers(folder, device)
    return scan(model, images(samples), device)


def decouple(values):
    # Sort detections by their location, discarding heatmap channel indices before downstream analysis.
    z = {}
    for k in ("color", "gray"):
        a = values[k].astype(float)
        j = np.lexsort((a[..., 1], a[..., 0]), axis=1)
        z[k] = np.take_along_axis(a, j[:, :, None], axis=1)
        z["luma_" + k] = np.take_along_axis(values["luma_" + k], j[:, None, :], axis=2)
    return z


def separation(x):
    a, b = np.triu_indices(4, 1)
    return np.linalg.norm(x[:, a] - x[:, b], axis=-1).min(-1)
