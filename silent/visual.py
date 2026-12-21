"""Shared visual scorer for two-call matching. Uses only unlabelled crops at inference."""

import hashlib, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))
import meter
from meter import torch
from torch import nn
import torch.nn.functional as F


def sha(b):
    return hashlib.sha256(b).hexdigest()


def save(p, v):
    with p.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(v, f, allow_nan=False, indent=2, sort_keys=True)
        f.write("\n")


def read(p):
    return json.loads(p.read_bytes())


def conv(n, m, s=1):
    return nn.Sequential(
        nn.Conv2d(n, m, 3, padding=1, stride=s, bias=False),
        nn.GroupNorm(4, m),
        nn.SiLU(),
    )


def reshape(u):
    assert u.ndim == 5 and u.shape[1:] == (2, 8, 56, 56)
    return u.reshape(-1, 8, 56, 56)


def encode(a, mode):
    x = reshape(a).float()
    if mode == "still":
        # The same two-view backbone sees a single selected time, in all channels.
        x = x[:, 4:5].expand_as(x)
    mean = x.mean(1, keepdim=True)
    blur = F.avg_pool2d(mean, 5, stride=1, padding=2, count_include_pad=False)
    scene = ((mean - 95.0) / 45.0).clamp(-3, 3)
    detail = torch.asinh((mean - blur) * 0.22)
    delta = torch.asinh((x[:, 1:] - x[:, :-1]) * 0.40)
    deviation = torch.asinh((x - mean) * 0.40)
    mag = delta.abs()
    if mode == "still":
        # Spatial bands keep the same channel count and supply useful contrast.
        gy = (torch.roll(mean, 1, 2) - torch.roll(mean, -1, 2)) * 0.08
        gx = (torch.roll(mean, 1, 3) - torch.roll(mean, -1, 3)) * 0.08
        lap = F.avg_pool2d(mean, 3, 1, 1, count_include_pad=False)
        z = torch.cat(
            (scene, detail, gx, gy, gx.abs(), gy.abs(), (mean - lap) * 0.3), 1
        )
        return torch.cat((z, z, z[:, :4]), 1)
    if mode == "motion":
        scene = scene * 0.0
        detail = detail * 0.0
    return torch.cat((scene, detail, deviation, mag, mag.mean(1, keepdim=True)), 1)


class Camera(nn.Module):
    def __init__(self, mode="clip"):
        super().__init__()
        assert mode in ("clip", "still", "motion")
        self.mode = mode
        self.tower = nn.Sequential(
            conv(18, 16, 2),
            conv(16, 16),
            conv(16, 24, 2),
            conv(24, 24),
            conv(24, 32, 2),
            conv(32, 32),
            conv(32, 32),
        )
        self.mix = nn.Sequential(
            nn.Linear(128, 40),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(40, 1, bias=False),
        )

    def forward(self, a):
        z = self.tower(encode(a, self.mode))
        u = torch.cat((z.mean((-1, -2)), torch.amax(z, (-1, -2))), 1)
        return self.mix(u.reshape(len(a), -1)).flatten()


def cast_items(media, y):
    # Return [pair, time, candidate A/B, view, step, height, width].
    # A and B here are a permutation of the candidate list chosen once per pair.
    n = len(media) // 2
    assert y.shape == (n * 2,) and (y[::2] != y[1::2]).all()
    ids = y.reshape(n, 2)
    return media[np.arange(2 * n).reshape(n, 2, 1), ids[:, None, :]].copy()


def augment(a):
    # View, candidate and time share a jitter for the entire pair.
    b = len(a)
    x = a.reshape(b, 64, 56, 56)
    with torch.no_grad():
        flip = torch.rand((b, 1, 1, 1), device=a.device) < 0.5
        x = torch.where(flip, x.flip(-1), x)
        k = torch.randint(-3, 4, (2, b), device=a.device)
        indices = torch.arange(56, device=a.device)
        r = (indices[None, :] + k[0, :, None]).clamp(0, 55)
        c = (indices[None, :] + k[1, :, None]).clamp(0, 55)
        x = torch.gather(x, 2, r[:, None, :, None].expand(-1, 64, -1, 56))
        x = torch.gather(x, 3, c[:, None, None, :].expand(-1, 64, 56, -1))
        x = x.float() * (
            0.83 + 0.34 * torch.rand((b, 1, 1, 1), device=a.device)
        ) + 12.0 * (torch.rand((b, 1, 1, 1), device=a.device) - 0.5)
    return x.reshape(-1, 2, 8, 56, 56)


def signed(logits):
    return logits[..., 0, 0] + logits[..., 1, 1] - logits[..., 0, 1] - logits[..., 1, 0]


def checkpoint(model):
    return {k: x.detach().cpu().numpy().copy() for k, x in model.state_dict().items()}


def load_model(weights, device, mode):
    net = Camera(mode)
    net.load_state_dict(
        {k: torch.from_numpy(a) for k, a in weights.items()}, strict=True
    )
    return net.to(device).eval()


@torch.no_grad()
def all_logits(net, items, batch=64):
    sh = items.shape[:-4]
    x = items.reshape(-1, 2, 8, 56, 56)
    net.eval()
    y = torch.cat([net(x[j : j + batch]) for j in range(0, len(x), batch)])
    assert torch.isfinite(y).all()
    return y.reshape(sh)


def fit(train, tune, seed, steps, device, mode, watch, batch=24, period=50):
    assert len(train) >= 20 and len(tune) >= 5
    meter.prepare(seed)
    q = torch.as_tensor(train, device=device)
    v = torch.as_tensor(tune, device=device)
    net = Camera(mode).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0016, weight_decay=0.03)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.0016,
        total_steps=steps,
        pct_start=0.1,
        div_factor=8.0,
        final_div_factor=8.0,
    )
    watch.step("ready")
    start = time.monotonic()
    reports = []
    best = -1.0e9
    for step in range(1, steps + 1):
        ids = torch.randint(0, len(q), (batch,), device=device)
        a = augment(q[ids])
        net.train()
        u = net(a).reshape(batch, 2, 2)
        diff = signed(u)
        diag = torch.stack((u[:, 0, 0] - u[:, 0, 1], u[:, 1, 1] - u[:, 1, 0]), dim=1)
        # One term assigns both observations and the other ranks the two visible birds per observation.
        loss = 0.57 * F.softplus(-diff).mean() + 0.43 * F.softplus(-diag).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()
        if step == 1 or step % period == 0 or step == steps:
            t = all_logits(net, v)
            correct = signed(t)
            qloss = F.softplus(-correct).mean().item()
            accuracy = (correct > 0.0).float().mean().item()
            row = dict(
                step=step,
                train_loss=loss.item(),
                tune_loss=qloss,
                tune_hit=int((correct > 0.0).sum().item()),
                n=len(tune),
            )
            reports.append(row)
            criterion = accuracy - 0.18 * qloss
            if criterion > best:
                best = criterion
                weights = checkpoint(net)
                selected = step
            watch.step("fit-" + str(seed) + "-" + str(step))
            if step % 200 == 0:
                print("CP", int(seed), "C", int(step), flush=True)
    final = load_model(weights, device, mode)
    chk = all_logits(final, v)
    elapsed = time.monotonic() - start
    return weights, dict(
        mode=mode,
        seed=seed,
        steps=steps,
        batch=batch,
        choice=selected,
        seconds=elapsed,
        parameters=sum(p.numel() for p in net.parameters()),
        metrics=reports,
        selected_hit=int((signed(chk) > 0).sum().item()),
        tune=len(tune),
    )
