"""Evaluate acoustic evidence after suppressing the best competing source in each frequency bin.

At each candidate, form the unit-norm near-field steering vector a. For
measured unit vector x estimate loudest rival b. Compare |a* x|² to
|(a* x) - (a* b) (b* x)|² / (1 - |a* b|² + .06).
This residual suppresses the other bird's direct path within that bin.
"""

from meter import Meter, torch, prepare
from torch import nn
from torch.nn import functional as F
import numpy as np
from source import CACHE, sha, save
from split import RATE, inputs, labels
from evidence import pose, track, norm, parameters
from arrival import T, K, WINDOW, fft
import json

BINS = np.arange(7, 167)


def scene(s, cal):
    a = s.audio.astype("f")
    n = a.shape[1]
    where = np.linspace(98, n - 98, T)
    ix = np.rint(where[:, None] + np.arange(-K // 2, K // 2)).astype(int)
    xy = np.pad(a - a.mean(-1, keepdims=True), ((0, 0), (K // 2, K // 2)))[
        :, ix + K // 2
    ]
    x = fft.rfft(xy * WINDOW, axis=-1)[:, :, BINS].transpose(1, 2, 0)
    u = x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-6)
    amplitude = np.abs(x)
    whiten = x / (amplitude + 1e-6) / np.sqrt(5.0)
    level = np.log(np.sqrt((amplitude**2).mean(-1)) + 1e-5)
    level = level - level.mean()
    loc, delay = parameters(cal)
    path = pose(s.poses)
    p = 0.6 * np.median(path, 0, keepdims=True) + 0.4 * track(path)
    d = norm(p[:, :, None, :] - loc).clip(30)
    angle = (
        (d * RATE / 343000 + delay)[:, :, None, :]
        * BINS[None, None, :, None]
        * (2 * np.pi / K)
    )
    # a is stored conjugated, with a modest distance correction.
    w = d ** (-0.55)
    w = w / norm(w)[..., None]
    a = (
        (np.exp(1j * angle) * w[:, :, None, :])
        .astype("complex64")
        .transpose(0, 2, 1, 3)
    )
    z = (a @ u[..., None])[..., 0]
    ph = (a @ whiten.astype("complex64")[..., None])[..., 0]
    z2 = np.abs(z) ** 2
    # For every hypothesis i choose the strongest other candidate j.
    m = z.shape[-1]
    rival = (z2[:, :, None, :] - 2 * np.eye(m)).argmax(-1)
    y = np.take_along_axis(z, rival, -1)
    rho = np.take_along_axis(a @ a.conj().swapaxes(-2, -1), rival[..., None], -1)[
        ..., 0
    ]
    residual = abs(z - rho * y) ** 2 / (1.06 - abs(rho) ** 2)

    # Include local spectral contrast and sound power, but no bird descriptors.
    def pool(x):
        return x.reshape(T, 32, 5, m).mean(2)

    q = pool(z2)
    r = pool(residual)
    l = level.reshape(T, 32, 5).mean(-1)
    obs = np.broadcast_to(l[..., None], q.shape)
    maps = [
        (q - 0.2) * 4,
        r * 4 - 0.8,
        (pool(abs(ph) ** 2) - 0.2) * 4,
        (q - pool(abs(y) ** 2)) * 4,
        (r - r.mean(-1, keepdims=True)) * 4,
        (pool(abs(rho) ** 2) - 0.2) * 4,
        obs,
        obs - l.mean(0)[None, :, None],
    ]
    b = np.stack(maps, 0).transpose(3, 0, 1, 2)
    return np.nan_to_num(b.astype("f"))


def build(data, cal):
    return np.stack([scene(s, cal) for s in data])


def make():
    cal = json.loads((CACHE / "calibration.json").read_bytes())
    for k in ["train", "tune"]:
        x = build(inputs(k), cal)
        np.save(CACHE / (k + "-tiles.npy"), x)
        y = labels(k)
        mean = (x[:, :, :6] * np.exp(x[:, :, 6:7].clip(-4, 3))).mean((-2, -1))
        print(k, x.shape, np.mean(mean.argmax(1) == y[:, None], axis=0))


def load(group):
    return np.load(CACHE / (group + "-tiles.npy"), allow_pickle=False)


def unit(h, k, stride=(1, 1)):
    return nn.Sequential(
        nn.Conv2d(h, k, 3, padding=1, stride=stride, bias=False),
        nn.BatchNorm2d(k),
        nn.SiLU(),
    )


class TileNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            unit(10, 24),
            unit(24, 28, (1, 2)),
            unit(28, 32),
            unit(32, 40, (1, 2)),
            unit(40, 40, (1, 2)),
        )
        self.t = nn.Sequential(
            unit(80, 48), unit(48, 40), nn.Dropout2d(0.15), unit(40, 32)
        )
        self.score = nn.Sequential(
            nn.Linear(32 * 5, 64), nn.SiLU(), nn.Dropout(0.2), nn.Linear(64, 1)
        )

    def forward(self, x):
        n, b, c, h, w = x.shape
        fr = torch.linspace(-1.0, 1.0, w, device=x.device)
        e = torch.linspace(-1.0, 1.0, h, device=x.device)
        x = torch.cat(
            [x, fr.expand(n, b, 1, h, w), e[:, None].expand(n, b, 1, h, w)], 2
        )
        f = self.f(x.flatten(0, 1)).reshape(n, b, -1, h, 4)
        other = f - f.mean(1, keepdim=True)
        t = self.t(torch.cat([f, other], 2).flatten(0, 1))
        v = torch.cat(
            [
                t.mean((2, 3)),
                t.amax((2, 3)),
                t[:, :, :6].mean((2, 3)),
                t[:, :, 6:-6].mean((2, 3)),
                t[:, :, -6:].mean((2, 3)),
            ],
            1,
        )
        return self.score(v).reshape(n, b)


@torch.no_grad()
def logits(m, x):
    m.eval()
    return torch.cat([m(z) for z in torch.split(x, 32)])


def loadnet(f):
    m = TileNet()
    with np.load(f, allow_pickle=False) as z:
        m.load_state_dict({k: torch.from_numpy(v) for k, v in z.items()})
    return m.eval()


def train(tag="tile", seed=383279, steps=700, device="cuda", ablate=False):
    assert tag.isalnum()
    directory = CACHE / tag
    directory.mkdir(exist_ok=True)
    guard = Meter(360, device)
    prepare(seed)
    m = TileNet().to(device)
    train = torch.from_numpy(load("train")).to(device)
    val = torch.from_numpy(load("tune")).to(device)
    if ablate:
        train[:, :, [1, 4, 5]] = 0
        val[:, :, [1, 4, 5]] = 0
    yt = torch.from_numpy(labels("train")).long().to(device)
    yv = torch.from_numpy(labels("tune")).long().to(device)
    b = 32
    record = dict(
        seed=seed,
        ablate=ablate,
        n_params=sum(v.numel() for v in m.parameters()),
        steps=steps,
        batch=b,
        validation=[],
        torch=str(torch.__version__),
        device=str(torch.cuda.get_device_name(0) if device == "cuda" else device),
    )
    print(record, flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=0.025)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.002, total_steps=steps, pct_start=0.1
    )
    best = 1e9
    guard.step("data")
    for it in range(steps):
        ix = torch.randint(0, len(yt), (b,), device=device)
        m.train()
        data = train[ix]
        if it % 3 != 0:
            keep = torch.rand(b, 1, 1, 1, 32, device=device) > 0.1
            data = data * keep + torch.randn_like(data) * 0.04
        pred = m(data)
        loss = F.cross_entropy(pred, yt[ix], label_smoothing=0.04)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2)
        opt.step()
        schedule.step()
        if (it + 1) % 50 == 0 or it + 1 == steps:
            guard.step(it + 1)
            pred = logits(m, val)
            cost = float(F.cross_entropy(pred, yv))
            rec = dict(
                step=it + 1,
                loss=cost,
                accuracy=float((pred.argmax(1) == yv).float().mean()),
                training=float(loss.detach()),
            )
            record["validation"].append(rec)
            if cost < best:
                best = cost
                top = {
                    k: v.detach().cpu().numpy().copy()
                    for k, v in m.state_dict().items()
                }
                record["selected"] = it + 1
                print("best", rec, flush=True)
    q = guard.step("end")
    record.update(
        peak_mib=max(p["allocated"] for p in guard.points) / 2**20,
        peak_temperature=max(p["temperature"] for p in guard.points),
        seconds=q["wall"],
        steps_trace=guard.points,
    )
    np.savez(directory / "weights.npz", **top)
    record["sha256"] = sha(directory / "weights.npz")
    save(directory / "training.json", record)
    print(
        "done",
        record["selected"],
        record["sha256"],
        round(q["wall"], 3),
        record["peak_mib"],
        record["peak_temperature"],
        flush=True,
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prepare", "fit"])
    p.add_argument("--tag", default="tile")
    p.add_argument("--seed", type=int, default=383279)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--ablate", action="store_true")
    a = p.parse_args()
    if a.stage == "prepare":
        make()
    else:
        train(a.tag, a.seed, device="cpu" if a.cpu else "cuda", ablate=a.ablate)
