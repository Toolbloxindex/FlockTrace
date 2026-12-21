"""Localize backpacks from the top camera. The model never reads transmitter data."""

from pathlib import Path
import sys, time, numpy as np
from camera import (
    H,
    W,
    pix_to_local,
    local_to_pix,
    images,
    points,
    PROJECT,
    HERE,
    STORE,
    sha,
    read,
    save,
)

sys.path.insert(0, str(PROJECT))
import meter
from meter import torch
from torch import nn
import torch.nn.functional as F


def unit(i, o, stride=1, kernel=3):
    return nn.Sequential(
        nn.Conv2d(i, o, kernel, stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(o),
        nn.SiLU(),
    )


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.layers = nn.Sequential(
            unit(c, c), nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)
        )

    def forward(self, v):
        return F.silu(v + self.layers(v))


class Marker(nn.Module):
    def __init__(self, gray=False):
        super().__init__()
        self.gray = gray
        self.a = nn.Sequential(unit(3, 16), unit(16, 24, 2), Residual(24))
        self.b = nn.Sequential(
            unit(24, 40, 2), Residual(40), Residual(40), unit(40, 24, kernel=1)
        )
        self.join = nn.Sequential(unit(48, 32), Residual(32), unit(32, 24))
        self.heat = nn.Conv2d(24, 5 if gray is True else 9, 1)
        nn.init.constant_(self.heat.bias, -3.6)

    def forward(self, p):
        x = (p[:, 0:1] - 125.0) / 34.0
        if self.gray:
            detail = (x - F.avg_pool2d(x, 5, 1, 2, count_include_pad=False)) * 3.0
            detail2 = x - F.avg_pool2d(x, 15, 1, 7, count_include_pad=False)
            z = torch.cat((x, detail, detail2), 1)
        else:
            u = (p[:, 1:2] - 116.0) / 10.0
            v = (p[:, 2:3] - 132.0) / 10.0
            z = torch.cat((x, u, v), 1)
        z = z.clamp(-6, 6).contiguous(memory_format=torch.channels_last)
        a = self.a(z)
        b = F.interpolate(self.b(a), size=a.shape[-2:], mode="nearest")
        return self.heat(self.join(torch.cat((a, b), 1)))


def load_net(path, device, gray):
    net = Marker(gray)
    with np.load(path, allow_pickle=False) as d:
        net.load_state_dict({k: torch.from_numpy(a) for k, a in d.items()}, strict=True)
    return net.to(device, memory_format=torch.channels_last).eval()


def sample(x, y, b=20, c=96):
    # Pick a visible site in 90% of draws. Background, orientation, location and color vary separately.
    device = x.device
    i = torch.randint(len(x), (b,), device=device)
    a = torch.arange(b, device=device)
    picked = y[i]
    core = picked[a, torch.randint(4, (b,), device=device), 2]
    uniform = torch.rand((b, 2), device=device)
    span = x.new_tensor([W - c, H - c], dtype=torch.float32)
    near = core - c / 2.0 + (uniform - 0.5) * (c * 0.73)
    offset = torch.where(torch.rand((b, 1), device=device) < 0.90, near, uniform * span)
    offset = torch.minimum(offset.clamp(min=0), span).round().long()
    t = torch.arange(c, device=device)
    sign = torch.rand((b, 2), device=device) < 0.5
    rx = torch.where(sign[:, 0, None], c - 1 - t, t) + offset[:, 0, None]
    ry = torch.where(sign[:, 1, None], c - 1 - t, t) + offset[:, 1, None]
    im = x[i[:, None, None], ry[:, :, None], rx[:, None, :]].float()
    q = picked - offset[:, None, None, :]
    q = torch.where(sign[:, None, None, :], c - 1 - q, q)
    swap = torch.rand((b,), device=device) < 0.5
    im = torch.where(swap[:, None, None, None], im.transpose(1, 2), im)
    q = torch.where(swap[:, None, None, None], q.flip(-1), q)
    bias = (torch.rand((b, 1, 1, 3), device=device) - 0.5) * im.new_tensor(
        [15.0, 4.0, 4.0]
    )
    gain = (torch.rand((b, 1, 1, 3), device=device) - 0.5) * 0.24 + 1.0
    im = (im - 128.0) * gain + 128.0 + bias
    return im.permute(0, 3, 1, 2), q


def target_heat(q, n, gray):
    x = q[..., 0, None, None] * 0.5
    y = q[..., 1, None, None] * 0.5
    axis = torch.arange(n, device=q.device, dtype=torch.float32)
    d2 = (axis - x).square() + (axis[:, None] - y).square()
    score = torch.exp(d2 * (-0.5 / (1.18**2)))
    merged = score.amax(1)
    if gray is True:
        return merged
    return torch.cat((merged, score[:, :, 2]), 1)


def loss_terms(y, target):
    # Normalized squared error downweights easy background, and a dense soft target loss.
    p = y.sigmoid()
    err = (p - target).square()
    loss = (err * (0.018 + target + 0.95 * p.detach())).sum() / target.sum().clamp(
        min=1.0
    )
    fg = -F.logsigmoid(y)
    bg = -F.logsigmoid(-y)
    focal = (
        target * fg * (1 - p).square() + (1.0 - target) ** 4 * bg * p.square()
    ).sum() / target.sum().clamp(min=1.0)
    return loss + 0.38 * focal


@torch.no_grad()
def decode(heat, which=5):
    u = heat[:, which : which + 4].float()
    n, m, h, w = u.shape
    # Mean of a local 3x3 neighborhood around each strongest response.
    peak, j = u.flatten(2).max(2)
    a, b = j % w, j // w
    t = torch.arange(-1, 2, device=u.device)
    dx, dy = torch.meshgrid(t, t, indexing="xy")
    x = (a[:, :, None] + dx.flatten()).clamp(0, w - 1)
    y = (b[:, :, None] + dy.flatten()).clamp(0, h - 1)
    val = torch.gather(u.flatten(2), 2, y * w + x)
    p = torch.softmax(val * 1.35, 2)
    xy = torch.stack(((p * x).sum(2), (p * y).sum(2)), -1) * 2.0
    return xy, peak


@torch.no_grad()
def gray_decode(heat):
    u = heat[:, 2].float()
    n, h, w = u.shape
    t = F.max_pool2d(u, 7, 1, 3)
    v = torch.where(t == u, u, -1e8)
    d, j = v.flatten(1).topk(4, dim=1)
    return torch.stack((j % w, j // w), -1) * 2.0, d


@torch.no_grad()
def predict(net, pixels, device, batch=10):
    net.eval()
    out = []
    for i in range(0, len(pixels), batch):
        v = torch.as_tensor(pixels[i : i + batch], device=device).float()
        heat = net(v)
        xy, pk = gray_decode(heat) if net.gray is True else decode(heat)
        out.append(torch.cat((xy, pk[:, :, None]), -1).cpu().numpy())
    r = np.concatenate(out)
    assert np.isfinite(r).all()
    return pix_to_local(r[:, :, :2]), r[:, :, 2]


def gaps(gt, xy, gray):
    truth = gt[:, :, 2]
    if gray is not True:
        return np.linalg.norm(truth - xy, axis=-1)
    import itertools

    m = truth.shape[1]
    d = np.linalg.norm(truth[:, :, None] - xy[:, None], axis=-1)
    options = d[:, np.arange(m), np.array(list(itertools.permutations(range(m))))]
    c = np.minimum(options, 100).sum(-1)
    return options[np.arange(len(c)), c.argmin(1)]


def describe(g, threshold=28):
    return dict(
        correct=int((g <= threshold).sum()),
        n=g.size,
        per_tag=(g <= threshold).sum(0).tolist(),
        per_frame=int((g <= threshold).all(1).sum()),
        median=float(np.median(g)),
        p90=float(np.quantile(g, 0.9)),
    )


def fit(a, b, seed, steps, device, gray, watch, batch=20, interval=125):
    meter.prepare(seed)
    x = torch.as_tensor(a[0].transpose(0, 2, 3, 1).copy(), device=device)
    y = torch.as_tensor(local_to_pix(a[1]).astype("f"), device=device)
    gt = b[1]
    net = Marker(gray).to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0027, weight_decay=0.025)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.0027,
        total_steps=steps,
        pct_start=0.1,
        div_factor=8.0,
        final_div_factor=10.0,
    )
    begin = watch.step("fit-" + str(seed))["wall"]
    metrics = []
    for step in range(1, steps + 1):
        net.train()
        im, points = sample(x, y, batch)
        heat = net(im)
        u = target_heat(points, heat.shape[-1], gray)
        loss = loss_terms(heat, u)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 4.0)
        opt.step()
        sched.step()
        if step == 1 or step % interval == 0 or step == steps:
            t = watch.step("advance-" + str(step))
            xy, pk = predict(net, b[0], device)
            g = gaps(gt, xy, gray)
            v = dict(
                step=step, loss=loss.item(), elapsed=t["wall"] - begin, **describe(g)
            )
            metrics.append(v)
            print(
                "CP",
                int(seed),
                "C",
                step,
                v["correct"],
                round(v["median"], 2),
                round(v["loss"], 4),
                round(v["elapsed"], 2),
                flush=True,
            )
    weights = {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}
    report = dict(
        metrics=metrics,
        steps=steps,
        seed=seed,
        gray=gray,
        parameters=sum(p.numel() for p in net.parameters()),
        batch=batch,
        elapsed=watch.step("end")["wall"] - begin,
    )
    return weights, report
