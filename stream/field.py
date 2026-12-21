"""Streaming microphone evidence. No pose, call time or candidate is an argument to infer()."""

from pathlib import Path
import sys, json, math
import trees
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import meter
from meter import torch
from torch import nn
import torch.nn.functional as F

HZ = 24414.0625
STEP = 256
WINDOW = 1024
RADIUS = 92
LENGTH = 2 * RADIUS + 1
K = 12
SPACING = 8
STEPS = 512


def read(p):
    return json.loads(p.read_bytes())


def at(x, device):
    return torch.as_tensor(x, device=device, dtype=torch.float32)


def loadcal():
    return read(ROOT.parent / "frozen/calibration.json")


def grid():
    q = np.stack(
        np.meshgrid(
            np.arange(200, 1201, 50),
            np.arange(-1550, -949, 50),
            np.arange(200, 601, 50),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    assert q.shape == (2457, 3)
    return q.astype("f")


class Space:
    def __init__(self, cal, device):
        self.device = device
        self.win = torch.hann_window(WINDOW, periodic=False, device=device)
        self.pairs = torch.triu_indices(5, 5, 1, device=device)
        self.band = torch.arange(16, 368, device=device)
        self.taper = at(
            np.clip(
                np.minimum((np.arange(513) - 15) / 11, (382 - np.arange(513)) / 20),
                0,
                1,
            ),
            device,
        )
        g = grid().astype(float)
        self.g = at(g, device)
        m = np.array(cal["locations"])
        delay = np.array(cal["delays"])
        d = np.linalg.norm(g[:, None, :] - m[None, :, :], axis=-1)
        delay = d * HZ / 343000 + delay
        left, right = np.triu_indices(5, 1)
        tau = delay[:, left] - delay[:, right]
        assert abs(tau).max() < RADIUS - 5
        raw = tau[:, :, None] + np.array([-3, -1, 0, 1, 3]) + RADIUS
        ix = raw.astype(int)
        self.lookup = torch.as_tensor(
            (ix + LENGTH * np.arange(10)[None, :, None]).reshape(-1), device=device
        )
        self.mix = at((raw - ix).reshape(-1), device)
        norm = (g - [650, -1250, 440]) / np.array([360, 240, 200])
        log = -np.log(d.clip(40))
        self.attrs = at(
            np.column_stack([norm, log - log.mean(1, keepdims=True)]), device
        )

    def observe(self, x):
        # Frame origin is the beginning of the audio file, never the labeled call.
        y = at(x, self.device)
        n = y.shape[1]
        assert y.shape[0] == 5 and n > WINDOW and torch.isfinite(y).all()
        pad = WINDOW // 2
        y = F.pad(y, (pad, pad)).unfold(1, WINDOW, STEP).transpose(0, 1)
        assert len(y) <= STEPS
        u = torch.fft.rfft((y - y.mean(-1, keepdim=True)) * self.win, dim=-1)
        mag = u.abs()
        e = mag[:, :, 16:368].square().reshape(len(y), 5, 16, 22).mean(3)
        log = (e + 1.0e-10).log() * 0.5
        loud = (e.mean(2) + 1.0e-10).log() * 0.5
        relative = loud - loud.mean(1, keepdim=True)
        peak = mag.amax(-1, keepdim=True)
        z = u / (mag + 0.022 * peak + 1.0e-7)
        a, b = self.pairs
        cross = z[:, a] * z[:, b].conj() * self.taper
        raw = torch.fft.irfft(cross, dim=-1)
        raw = torch.cat([raw[:, :, -RADIUS:], raw[:, :, : RADIUS + 1]], dim=2)
        assert raw.shape == (len(y), 10, LENGTH)
        pair = raw.amax(2)
        moment = raw.square().mean(2).sqrt()
        sound = log.mean(1)
        flux = F.pad(torch.diff(sound, dim=0).relu(), (0, 0, 1, 0))
        v = torch.cat([sound, flux, relative, pair, moment], dim=1)
        # 5 nearby frames. Half precision storage only.
        smooth = F.avg_pool1d(
            raw.reshape(len(y), -1).T[None], 5, 1, 2, count_include_pad=False
        )[0].T
        return dict(x=v.cpu().numpy(), gcc=smooth.to(torch.float16).cpu().numpy())

    def evaluate(self, gcc, relative):
        x = gcc.float().reshape(len(gcc), -1)
        low = torch.index_select(x, 1, self.lookup)
        high = torch.index_select(x, 1, self.lookup + 1)
        u = torch.lerp(low, high, self.mix).reshape(len(x), len(self.g), 10, 5)
        norm = (u[:, :, :, 2] * 12).sum(-1)
        soft = (u.amax(-1) * 12).sum(-1)
        rel = relative[:, None].expand(-1, len(self.g), -1)
        h = torch.cat(
            [
                u.flatten(2) * 18,
                self.attrs[None].expand(len(x), -1, -1),
                rel,
                rel - self.attrs[None, :, 3:],
            ],
            -1,
        )
        return h, norm, soft


class Point(nn.Module):
    # A shared learned response surface over known propagation delays.
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(68, 40), nn.SiLU(), nn.Linear(40, 24), nn.SiLU(), nn.Linear(24, 1)
        )

    def forward(self, h):
        return self.net(h).squeeze(-1)


class Block(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv1d(c, c, 3, padding=d, dilation=d),
            nn.BatchNorm1d(c),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Conv1d(c, c, 1),
        )

    def forward(self, z):
        return z + self.f(z)


class Proposals(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv1d(57, 48, 3, padding=1),
            nn.BatchNorm1d(48),
            nn.SiLU(),
            Block(48, 1),
            Block(48, 2),
            Block(48, 4),
            Block(48, 8),
            nn.Conv1d(48, 16, 1),
            nn.SiLU(),
            nn.Conv1d(16, 1, 1),
        )

    def forward(self, x):
        return self.f(x.transpose(1, 2)).squeeze(1)


def moments(z):
    ids = np.argsort(-np.asarray(z), kind="stable")
    result = []
    for i in ids:
        if i < 4 or i >= len(z) - 4:
            continue
        if all(abs(i - j) >= SPACING for j in result):
            result.append(int(i))
            if len(result) == K:
                break
    assert len(result) == K
    return np.array(result)


def labelled(raw, clock, truth):
    # Supervise localization at two interior points and one midpoint. Missing
    # annotations carry no pose. Timing targets reward hitting a verified region.
    length = len(raw["x"])
    y = np.zeros(length, "f")
    frames = []
    for left, right, *xyz in truth:
        a, b = (np.array([left, right]) + clock) * HZ / STEP
        assert -1 <= a < b <= length + 1, (a, b, length, clock)
        mid = (a + b) * 0.5
        fit = np.exp(-0.5 * ((np.arange(length) - mid) / max(1.7, (b - a) * 0.30)) ** 2)
        y = np.maximum(y, fit.astype("f"))
        frames.extend((int(round(a + r * (b - a))), xyz) for r in [0.25, 0.5, 0.75])
    idx, xyz = zip(*frames)
    i = np.asarray(idx)
    return dict(
        gcc=raw["gcc"][i],
        relative=raw["x"][i, 32:37],
        xyz=np.asarray(xyz, "f"),
        y=np.pad(y, (0, STEPS - length)),
        x=np.pad(raw["x"], ((0, STEPS - length), (0, 0))),
        length=length,
        ref=truth,
        clock=clock,
    )


def combine(batch, device):
    def stack(k):
        return at(np.stack([v[k] for v in batch]), device)

    def cat(k):
        return at(np.concatenate([v[k] for v in batch]), device)

    x, y = stack("x"), stack("y")
    mask = torch.arange(STEPS, device=device)[None, :] < stack("length")[:, None]
    return x, y, mask, cat("gcc"), cat("relative"), cat("xyz")


def targets(grid, xyz):
    a = -(grid[None, :, :] - xyz[:, None, :]).square().sum(2) / (2 * 42**2)
    return torch.softmax(a, 1)


def drift(p, g, x):
    return ((p @ g - x).square().sum(-1) + 1.0).sqrt()


def smoothmean(logits, g, scale=1.0):
    # Local expectation near the mode prevents an average between two perches.
    peak = g[logits.argmax(1)]
    close = (peak[:, None] - g[None]).square().sum(2) <= 175**2
    return (scale * logits).masked_fill(~close, -1e8).softmax(1) @ g


def balanced(z, y, mask):
    return (
        (F.softplus(z) * (1 - y) + F.softplus(-z) * (y * 9)) * mask
    ).sum() / mask.sum()


def params(net):
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def build(space, train, tune, steps, seed, progress):
    meter.prepare(seed)
    dev = space.device
    x, y, mask, g, r, xyz = combine(train, dev)
    vx, vy, vm, vg, vr, vxyz = combine(tune, dev)
    mu = x[mask].mean(0)
    std = x[mask].std(0).clamp(min=1e-4)

    def fixed(x, m):
        return ((x - mu) / std).clamp(-5, 5) * m[:, :, None]

    x = fixed(x, mask)
    vx = fixed(vx, vm)
    grid = space.g
    point = Point().to(dev)
    time_net = Proposals().to(dev)
    ops = list(point.parameters()) + list(time_net.parameters())
    opt = torch.optim.AdamW(ops, lr=0.003, weight_decay=0.01)
    best = [None, None]
    trace = []

    def evaluate(i):
        point.eval()
        time_net.eval()
        with torch.no_grad():
            timing = balanced(time_net(vx), vy, vm).item()
            dist = []
            for j in range(0, len(vg), 32):
                u = space.evaluate(vg[j : j + 32], vr[j : j + 32])[0]
                z = point(u)
                pos = smoothmean(z, grid)
                dist.extend((pos - vxyz[j : j + 32]).norm(dim=1).cpu().tolist())
            lc = float(np.mean(dist))
        trace.append(dict(step=i, bce=round(timing, 6), mm=round(lc, 3)))
        for k, (loss, model) in enumerate([(timing, time_net), (lc, point)]):
            if best[k] is None or loss < best[k][0]:
                best[k] = (loss, i, params(model))
        progress(i, trace[-1])
        point.train()
        time_net.train()

    for i in range(1, steps + 1):
        for u in opt.param_groups:
            u["lr"] = 0.00032 + 0.003 * (1 + math.cos(math.pi * i / steps)) * 0.5
        opt.zero_grad(set_to_none=True)
        a = torch.randint(len(x), (16,), device=dev)
        z = time_net(x[a] + 0.06 * torch.randn_like(x[a]))
        loss = balanced(z, y[a], mask[a])
        b = torch.randint(len(g), (48,), device=dev)
        h, _, _ = space.evaluate(g[b], r[b])
        powers = point(h)
        pred = F.log_softmax(powers, 1)
        p = pred.exp()
        loss = (
            loss
            - (targets(grid, xyz[b]) * pred).sum(1).mean()
            + drift(p, grid, xyz[b]).mean() * 0.003
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ops, 5)
        opt.step()
        if i % 100 == 0 or i in [1, steps]:
            evaluate(i)
    time_net.load_state_dict(best[0][2])
    point.load_state_dict(best[1][2])
    with torch.no_grad():
        true = xyz[1::3]
        count = sum(targets(grid, x).sum(0) for x in true.split(50))
        prior = torch.log(count + 0.05)
    alt, metadata = trees.train(train)
    return dict(
        time=time_net.eval(), point=point.eval(), mean=mu, std=std, prior=prior, **alt
    ), dict(trace=trace, steps=[r[1] for r in best], seed=seed, control=metadata)


def archive(path, model):
    d = {k: model[k].cpu().numpy() for k in ("mean", "std", "prior")}
    for k in ("point", "time"):
        d.update(
            {k + "." + name: v.cpu().numpy() for name, v in params(model[k]).items()}
        )
    d.update({k: model[k] for k in ("trees", "base")})
    np.savez_compressed(path, **d)


def restore(path, device):
    with np.load(path, allow_pickle=False) as f:
        out = {k: at(f[k], device) for k in ("mean", "std", "prior")}
        out.update({k: f[k] for k in ("trees", "base")})
        for k, module in [("point", Point()), ("time", Proposals())]:
            module.load_state_dict(
                {j: torch.as_tensor(f[k + "." + j]) for j in module.state_dict()}
            )
            out[k] = module.to(device).eval()
    return out


@torch.no_grad()
def proposals(net, x):
    val = at(x, net["mean"].device)
    z = ((val - net["mean"]) / net["std"]).clamp(-5, 5)
    score = net["time"](z[None])[0].cpu().numpy()
    energy = x[:, 0:16].mean(1)
    flux = x[:, 16:32].mean(1)
    phase = x[:, 37:47].mean(1)
    features = {
        "learn": score,
        "boost": trees.predict(x, net),
        "intensity": energy,
        "flux": flux,
        "phase": phase,
        "delayed": np.pad(flux[:-2], (2, 0), constant_values=-1.0e6),
    }
    return {k: moments(r) for k, r in features.items()}, score


@torch.no_grad()
def infer(space, net, raw):
    proposals_by_key, score = proposals(net, raw["x"])
    ids = np.concatenate(list(proposals_by_key.values()))
    q = at(raw["gcc"][ids], space.device)
    rel = at(raw["x"][ids, 32:37], space.device)
    h, plain, soft = space.evaluate(q, rel)
    pos = net["point"](h)
    g = space.g
    modes = {
        "field": smoothmean(pos, g),
        "phase": smoothmean(plain, g, 0.75),
        "peak": g[plain.argmax(1)],
        "window": smoothmean(soft, g, 0.75),
        "posterior": smoothmean(plain * 0.8 + net["prior"], g),
        "prior": g[net["prior"].argmax()].expand(len(q), -1),
    }
    by = {}
    for i, (name, indices) in enumerate(proposals_by_key.items()):
        for model, value in modes.items():
            sl = slice(i * K, (i + 1) * K)
            # Integer frame and rounded millimetres are the reporting precision.
            by[name + "_" + model] = np.column_stack(
                [indices, np.rint(value[sl].cpu().numpy())]
            ).astype("int16")
    return by, score


@torch.no_grad()
def dense(space, net, raw, keep=False):
    x = raw["x"]
    _, score = proposals(net, x)
    smoother = trees.predict(x, net)
    records = {}
    sharp = {}
    g = space.g
    prior = net["prior"]
    for i in range(0, len(x), 56):
        sl = slice(i, i + 56)
        h, plain, soft = space.evaluate(
            at(raw["gcc"][sl], space.device), at(x[sl, 32:37], space.device)
        )
        point = net["point"](h)
        pred = {
            "field": point,
            "phase": plain * 0.75,
            "posterior": plain * 0.8 + prior,
            "mix": 0.65 * point + 0.32 * plain + 0.25 * prior,
        }
        for name, value in pred.items():
            pos = smoothmean(value, g)
            hit = (pos[:, None] - g[None]).square().sum(2) <= 75**2
            wt = (value.softmax(1) * hit).sum(1)
            records.setdefault(name, []).append(pos.cpu().numpy())
            sharp.setdefault(name, []).append(wt.cpu().numpy())
    positions = {k: np.concatenate(v) for k, v in records.items()}
    concentration = {k: np.concatenate(v) for k, v in sharp.items()}
    by = {}
    tcn = 1 / (1 + np.exp(-np.clip(score, -20, 20)))
    forest = np.sqrt(smoother.clip(0, 1))
    mean = 0.57 * tcn + 0.43 * forest
    phase = np.maximum(0.0, x[:, 37:47]).mean(1)
    loud = x[:, :16].mean(1)
    flux = x[:, 16:32].mean(1)
    for name, q in concentration.items():
        for tag, value in [
            ("timing", tcn),
            ("tabular", forest),
            ("union", mean),
            ("clarity", phase),
            ("rise", flux),
            ("loud", np.exp(np.clip(loud * 0.3, -20, 20))),
        ]:
            rank = value * (0.1 + q)
            idx = moments(rank)
            by[tag + "_" + name] = np.column_stack(
                [idx, np.rint(positions[name][idx])]
            ).astype("int16")
    if keep:
        return by, positions, concentration, mean, tcn, forest
    return by
