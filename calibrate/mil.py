"""Learn to tell synchronized groups of possible callers from groups at the wrong time.

There is one conditional scorer for every animal. No index, bird identity, caller
label or location coordinate enters the network. The residual geometry is passed
only to the sampler. Training groups contain at least one potential sound source.
"""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import meter
from meter import torch
from torch import nn
from arrays import LEFT, RIGHT, delays, R

HALF = 11


class Scenes:
    def __init__(self, cc, pos, level, rms, cal, device):
        self.device = device
        self.n = len(cc)

        def tensor(x, dtype=torch.float):
            return torch.as_tensor(x, dtype=dtype, device=device)

        c = cc / (0.010 + abs(cc).max(axis=-1, keepdims=True))
        self.curve = tensor(c.transpose(0, 2, 3, 1).copy())
        self.tdoa = tensor(delays(pos, cal) + R)
        d = np.linalg.norm(pos[..., None, :] - np.asarray(cal["mics"]), axis=-1).clip(
            min=10
        )
        self.expected = tensor(np.log(d[..., RIGHT] / d[..., LEFT]))
        diff = np.log(1.0e-9 + rms[:, LEFT]) - np.log(1.0e-9 + rms[:, RIGHT])
        x = level[:, LEFT].astype("f") - level[:, RIGHT].astype("f")
        self.heard = tensor(
            np.stack([diff, x.mean(-1), x.std(-1), np.median(x, axis=-1)], axis=-1)
        )
        self.pair = tensor(np.arange(10), torch.long).view(1, 1, 1, 10, 1)
        self.delta = tensor(np.arange(-HALF, HALF + 1))
        assert np.isfinite(c).all() and self.n == len(pos) == len(level) == len(rms)

    def extract(self, sound, poses):
        t = self.tdoa[poses][..., None] + self.delta
        t = t.clamp(0, 2 * R - 0.0001)
        lag = t.long()
        w = (t - lag)[..., None]
        obs = sound[:, None, None, None, None]
        c = self.curve[obs, self.pair, lag]
        curve = c + w * (self.curve[obs, self.pair, lag + 1] - c)
        raw = self.heard[sound][:, None, None]
        a = self.expected[poses][..., None]
        err = raw[..., :2] - a
        return curve.flatten(-2), torch.cat(
            (err, raw[..., 2:3].expand_as(a), raw[..., 3:] - a), -1
        )


class Scorer(nn.Module):
    def __init__(self, use_levels=False):
        super().__init__()
        self.use_levels = use_levels
        d = 2 * (2 * HALF + 1) + (4 if use_levels else 0)
        self.encode = nn.Sequential(
            nn.Linear(d, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU()
        )
        self.read = nn.Sequential(nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, cc, level):
        x = torch.cat((cc * 3, level), -1) if self.use_levels else cc * 3
        f = self.encode(x)
        pool = torch.cat((f.mean(-2), f.amax(-2)), -1)
        return self.read(pool).squeeze(-1)


def inputs(b, take, cal, device):
    return Scenes(*(b[k][take] for k in ("cc", "pos", "level", "rms")), cal, device)


def train(
    examples,
    files,
    days,
    seed,
    steps,
    timer,
    levels=False,
    batch=48,
    decoys=5,
    trace=None,
):
    meter.prepare(seed)
    generator = np.random.default_rng(seed)
    dev = examples.device
    assert len(files) == examples.n == len(days)
    # Choose wrong groups on the same day. Never sample the same recording twice for a sound.
    index = np.arange(examples.n)
    lookup = {
        g: index[(files != g) & (days == days[list(files).index(g)])]
        for g in np.unique(files)
    }
    assert all(len(v) >= decoys for v in lookup.values())
    model = Scorer(levels).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0022, weight_decay=0.025)
    anneal = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00018)
    z = torch.zeros(batch, dtype=torch.long, device=dev)
    stats = []
    losses = []
    for step in range(1, steps + 1):
        chosen = generator.integers(len(files), size=batch)
        fake = np.stack(
            [generator.choice(lookup[files[i]], decoys, replace=False) for i in chosen],
            axis=0,
        )
        take = torch.as_tensor(np.column_stack([chosen, fake]), device=dev)
        x = examples.extract(take[:, 0], take)
        logits = model(*x)
        loss = nn.functional.cross_entropy(logits.logsumexp(-1), z)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        anneal.step()
        losses.append(loss.detach())
        if not step % 50 or step == steps:
            t = timer.step(f"mil {step}")
            v = float(torch.stack(losses).mean().item())
            assert np.isfinite(v)
            stats.append([step, v])
            losses = []
            if trace and (step % 200 == 0 or step == steps):
                trace(model.eval(), step, v, t)
                model.train()
    return model.eval(), stats


@torch.inference_mode()
def predict(model, examples, swap=None):
    result = []
    for i in range(0, examples.n, 128):
        take = torch.arange(i, min(i + 128, examples.n), device=examples.device)
        poses = (
            take
            if swap is None
            else torch.as_tensor(swap[i : i + len(take)], device=examples.device)
        )
        x = examples.extract(take, poses[:, None])
        result.append(model(*x)[:, 0].cpu().numpy())
    return np.concatenate(result)


def save(model, p):
    np.savez(p, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})


def restore(p, levels):
    model = Scorer(levels)
    with np.load(p, allow_pickle=False) as f:
        model.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files})
    return model.eval()
