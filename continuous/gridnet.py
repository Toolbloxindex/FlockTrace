"""Predict an overhead location distribution from each tag using no camera input at inference."""

from snapshots import reference, development, original, radio
from spatial import norm, nearest_coupling, evaluate
from pull import PROJECT, HERE
import numpy as np
from pathlib import Path
import math, sys, time

sys.path.insert(0, str(PROJECT))
import meter
from meter import torch
from torch import nn
import torch.nn.functional as F

NX, NY = 32, 20
PITCH = 60.0
CX, CY = 980.0, 640.0


def grid(device):
    x = PITCH * (torch.arange(NX, device=device) - (NX - 1) * 0.5) + CX
    y = PITCH * (torch.arange(NY, device=device) - (NY - 1) * 0.5) + CY
    return torch.stack(torch.meshgrid(x, y, indexing="xy"), -1).reshape(-1, 2)


def signals(raw, kind):
    # The projector has the same number of inputs and weights under each signal ablation.
    x = radio(raw, "both")
    x[..., 12:] += 56.0 / 6.0
    if kind == "power":
        x[..., :12] = 0.0
    if kind == "phase":
        x[..., 12:] = 0.0
    assert kind in ("both", "power", "phase")
    tag = np.broadcast_to(np.eye(4), (len(x), 4, 4))
    return np.concatenate([x.clip(-5, 5), tag], -1).astype("f")


class Wave(nn.Module):
    def __init__(self, width=192):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.stream = nn.Sequential(
            nn.Linear(width, width * 2),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(width * 2, width),
        )

    def forward(self, x):
        return x + self.stream(self.norm(x))


class Map(nn.Module):
    def __init__(self, width=192):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(20, width),
            Wave(width),
            Wave(width),
            Wave(width),
            Wave(width),
            nn.LayerNorm(width),
            nn.Linear(width, NX * NY),
        )

    def forward(self, x):
        return self.layers(x)


def project(gt, device, sigma):
    d2 = (gt[:, None] - grid(device)).square().sum(-1)
    return torch.softmax(d2 * (-0.5 / sigma**2), dim=-1)


def decode(scores, device):
    g = grid(device)
    # Choose the center maximizing posterior support in a local disc, then refine it.
    dist2 = (g.unsqueeze(0) - g.unsqueeze(1)).square().sum(-1)
    broad = torch.exp(dist2 * (-0.5 / 84.0**2))
    loc = (scores @ broad).argmax(-1)
    p = scores * broad[loc]
    return (p @ g) / p.sum(-1, keepdim=True)


def score_at(probs, locations, device, sigma=54.0):
    b = len(locations)
    z = torch.as_tensor(locations, dtype=torch.float32, device=device)
    kernel = project(z.reshape(b * 4, 2), device, sigma).reshape(b, 4, -1)
    return (probs.reshape(b, 4, -1) @ kernel.transpose(1, 2)).clamp(min=1e-12).log()


@torch.no_grad()
def apply(nets, x):
    return sum(net.eval()(x).softmax(-1) for net in nets) / len(nets)


@torch.no_grad()
def evaluate_net(nets, v, kind, device, batch=2048):
    z = torch.as_tensor(signals(v, kind), device=device)
    q = z.reshape(-1, 20)
    p = torch.cat([apply(nets, q[i : i + batch]) for i in range(0, len(q), batch)])
    xy = decode(p, device).reshape(-1, 4, 2).cpu().numpy()
    return p, xy


def grade(p, xy, y, device):
    err = norm(xy - y)
    order = y[:, :, 0].argsort(1)
    loc = np.take_along_axis(y, order[:, :, None], axis=1)
    s = score_at(p, loc, device, 45.0).cpu().numpy()
    return dict(
        median=float(np.median(err)),
        mean=float(np.mean(err)),
        within=float(np.mean(err <= 120)),
        p90=float(np.quantile(err, 0.90)),
        assigned=evaluate(s, order.argsort(1)),
    )


def fit(a, b, kind, device, seed, steps, watch, batch=768, width=192):
    meter.prepare(seed)
    train = torch.as_tensor(signals(a["rf"], kind), device=device).reshape(-1, 20)
    gt = torch.as_tensor(a["pos"], device=device).reshape(-1, 2)
    net = Map(width).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.025)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.002,
        total_steps=steps,
        pct_start=0.1,
        div_factor=8.0,
        final_div_factor=10.0,
    )
    begin = watch.step("prepare")["wall"]
    track = []
    for j in range(1, steps + 1):
        ids = torch.randint(len(train), (batch,), device=device)
        x = train[ids]
        y = gt[ids]
        x = torch.cat((x[:, :16] + 0.036 * torch.randn_like(x[:, :16]), x[:, 16:]), 1)
        net.train()
        s = net(x)
        target = project(y, device, 34.0)
        loss = -(target * F.log_softmax(s, dim=-1)).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()
        sched.step()
        if j == 1 or j % 500 == 0 or j == steps:
            t = watch.step("train-" + str(j))
            info = dict(
                step=j, loss=float(loss.detach().item()), elapsed=t["wall"] - begin
            )
            if b is not None:
                p, xy = evaluate_net([net], b["rf"][b["center"]], kind, device)
                info.update(grade(p, xy, b["pos"][b["center"]], device))
            track.append(info)
            print("CP", int(seed), "C", j, info, flush=True)
    wt = {k: r.detach().cpu().numpy().copy() for k, r in net.state_dict().items()}
    report = dict(
        metrics=track,
        steps=steps,
        seed=seed,
        kind=kind,
        parameters=sum(p.numel() for p in net.parameters()),
        batch=batch,
        elapsed=watch.step("done")["wall"] - begin,
    )
    return wt, report


if __name__ == "__main__":
    a = reference()
    b = development()
    dev = "cuda"
    w = meter.Meter(360, dev)
    wt, r = fit(a, b, "both", dev, 723915, 3200, w)
    print(r["parameters"], r["elapsed"], max(t["temperature"] for t in w.points))
