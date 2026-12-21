"""A three-dimensional radio fingerprint model for known devices in the same aviary."""

from pathlib import Path
import numpy as np
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path[:0] = [str(PROJECT), str(PROJECT / "radio"), str(PROJECT / "stream")]
import meter
from meter import torch
from torch import nn
import torch.nn.functional as F
from antenna import DATE, cached, sha, read, save
from lookup import ORDER, radio, KINDS
from scipy.spatial import cKDTree

WIDTH = 128
NODES = 384
SPREAD = 14.0
RADIUS = 32.0


def bank(k):
    sample = cached(DATE[k][0])
    y = sample["pose"][:, ORDER[k], 2]
    x = sample["rf"]
    assert (
        y.dtype == x.dtype == np.float32 and len(y) == {1: 19541, 2: 45095, 5: 16815}[k]
    )
    return dict(
        pos=np.ascontiguousarray(y),
        rf=np.ascontiguousarray(x),
        sources=sample["recording"],
        path=sample["path"],
        length=sample["length"],
    )


def digest(data):
    b = b"".join(
        np.ascontiguousarray(data[k], dtype="<f4").tobytes()
        for k in ("pos", "rf", "length")
    )
    return sha(b + ("\n".join(data["path"])).encode())


def landmarks(pos):
    # Quantize to micrometres before making the codebook to avoid BLAS-dependent ties.
    q = np.rint(pos.reshape(-1, 3).astype(float) * 1000.0).astype("i8")
    bins, inv, count = np.unique(
        q // 18000, axis=0, return_inverse=True, return_counts=True
    )
    total = np.zeros((len(bins), 3), dtype="i8")
    np.add.at(total, inv.ravel(), q)
    z = total // count[:, None]
    assert len(z) >= NODES
    selected = [np.argmax(count)]
    dist = np.full(len(z), 2**60, dtype="i8")
    importance = 2 + np.floor(np.sqrt(count)).astype("i8")
    while len(selected) < NODES:
        d = ((z - z[selected[-1]]) ** 2).sum(-1)
        dist = np.minimum(d, dist)
        selected.append(np.argmax(dist * importance))
    nodes = z[selected].copy()
    for _ in range(5):
        bucket = cKDTree(nodes).query(q, k=1, workers=1)[1]
        sum_xyz = np.zeros((NODES, 3), dtype="i8")
        np.add.at(sum_xyz, bucket, q)
        n = np.bincount(bucket, minlength=NODES)
        keep = n > 0
        nodes[keep] = sum_xyz[keep] // n[keep, None]
    return (nodes.astype(float) * 0.001).astype("f")


def signals(raw, kind):
    assert kind in KINDS
    x = radio(raw, "both")
    x[..., 12:] += 56.0 / 6.0
    if kind == "power":
        x[..., :12] = 0
    if kind == "phase":
        x[..., 12:] = 0
    tag = np.broadcast_to(np.eye(4)[: x.shape[1]], (*x.shape[:2], 4))
    return np.concatenate([x.clip(-5, 5), tag], -1).astype("f")


class Wave(nn.Module):
    def __init__(self, width):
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


class Engine(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(20, WIDTH),
            *[Wave(WIDTH) for _ in range(4)],
            nn.LayerNorm(WIDTH),
            nn.Linear(WIDTH, NODES),
        )

    def forward(self, x):
        return self.layers(x)


def gaussian(a, b, sigma):
    dist = (a[:, None] - b).square().sum(-1)
    return torch.exp(dist * (-0.5 / sigma**2))


def decode(p, nodes, window=RADIUS):
    kernel = gaussian(nodes, nodes, window)
    peak = (p @ kernel).argmax(-1)
    w = p * kernel[peak]
    y = (w @ nodes) / w.sum(-1, keepdim=True)
    support = (p * ((y[:, None] - nodes).square().sum(-1) <= 50.0**2)).sum(-1)
    return y, support


def unpack(weights, device):
    model = Engine()
    src = model.state_dict()
    assert set(src) == set(weights)
    for k, t in src.items():
        w = weights[k]
        assert w.shape == t.shape and w.dtype == np.float16 and np.isfinite(w).all()
        t.copy_(torch.from_numpy(w.astype("f")))
    return model.eval().to(device)


@torch.no_grad()
def predict(nets, anchor, raw, kind, device="cpu", batch=1536, keep=False):
    x = signals(raw, kind)
    f = torch.as_tensor(x, device=device).reshape(-1, 20)
    g = torch.as_tensor(anchor, device=device)
    guesses = []
    confidence = []
    distribution = []
    for q in f.split(batch):
        p = sum(m.eval()(q).softmax(-1) for m in nets) / len(nets)
        xyz, c = decode(p, g)
        guesses.append(xyz.cpu().numpy())
        confidence.append(c.cpu().numpy())
        if keep:
            distribution.append(p.cpu().numpy())
    out = dict(
        estimate=np.concatenate(guesses).reshape(*x.shape[:2], 3),
        mass=np.concatenate(confidence).reshape(x.shape[:2]),
    )
    if keep:
        out["distribution"] = np.concatenate(distribution).reshape(*x.shape[:2], -1)
    return out


def metrics(guess, y):
    err = np.linalg.norm(guess.astype(float) - y, axis=-1)
    return dict(
        count=int(err.size),
        hits=int((err <= 50.0).sum()),
        broad=int((err <= 100.0).sum()),
        median=float(np.median(err)),
        p90=float(np.quantile(err, 0.90)),
        mean=float(np.mean(err)),
    )


def fit(a, nodes, kind, device, seed, steps, watch, batch=768, dev=None):
    meter.prepare(seed)
    train = torch.as_tensor(signals(a["rf"], kind), device=device).reshape(-1, 20)
    gt = torch.as_tensor(a["pos"], device=device).reshape(-1, 3)
    g = torch.as_tensor(nodes, device=device)
    net = Engine().to(device)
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
        x = torch.cat(
            (
                x[:, :16]
                + 0.036 * torch.randn_like(x[:, :16]) * (train[ids, :16] != 0),
                x[:, 16:],
            ),
            1,
        )
        net.train()
        s = net(x)
        target = torch.softmax(
            (y[:, None] - g).square().sum(-1) * (-0.5 / SPREAD**2), dim=-1
        )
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
            assert np.isfinite(info["loss"])
            if dev is not None:
                est = predict([net], nodes, dev["rf"], kind, device)["estimate"]
                info.update(metrics(est, dev["pos"]))
                print("Dev", info, flush=True)
            track.append(info)
            print("CP", int(seed), "C", j, flush=True)
    wt = {
        k: r.detach().cpu().numpy().astype("<f2") for k, r in net.state_dict().items()
    }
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
