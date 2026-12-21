"""Learn how nearby calibration matches support a pairing without a fixed slot prior."""

import sys, itertools, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import meter
from meter import torch
from torch import nn
import torch.nn.functional as F


class Neighbors(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(16, 32),
            nn.SiLU(),
            nn.Linear(32, 24),
            nn.SiLU(),
            nn.Linear(24, 16),
            nn.SiLU(),
        )
        self.mix = nn.Sequential(
            nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 24), nn.LayerNorm(24)
        )
        self.base = nn.Sequential(nn.Linear(24, 24), nn.SiLU(), nn.Linear(24, 1))
        self.grade = nn.Sequential(
            nn.Linear(72, 40), nn.SiLU(), nn.Dropout(0.10), nn.Linear(40, 1, bias=False)
        )

    def forward(self, x):
        # x[scene,radio,candidate,side,neighbor,feature]
        h = self.encode(x)
        u = torch.cat((h.mean(-2), torch.amax(h, -2), h[..., 0, :]), -1)
        z = self.mix(u.flatten(-2))
        context = torch.cat(
            (
                z,
                z.mean(1, keepdim=True).expand_as(z),
                z.mean(2, keepdim=True).expand_as(z),
            ),
            -1,
        )
        return self.base(z).squeeze(-1) + self.grade(context).squeeze(-1)


def matrix(m, device):
    p = torch.tensor(list(itertools.permutations(range(m))), device=device)
    return F.one_hot(p, m).float().reshape(len(p), m * m).T.contiguous()


def save_model(model):
    return {k: x.detach().cpu().numpy().copy() for k, x in model.state_dict().items()}


def load_model(weights, device):
    net = Neighbors()
    net.load_state_dict(
        {k: torch.from_numpy(a) for k, a in weights.items()}, strict=True
    )
    return net.to(device).eval()


@torch.no_grad()
def logits(net, x, batch=144):
    net.eval()
    y = torch.cat([net(x[j : j + batch]) for j in range(0, len(x), batch)])
    assert torch.isfinite(y).all()
    return y


def learn(train, seed, steps, device, monitor, batch=160, check=None, interval=200):
    meter.prepare(seed)
    tt = [torch.as_tensor(z, device=device) for z in train]
    maps = {q.shape[1]: matrix(q.shape[1], device) for q in tt}
    net = Neighbors().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.012)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.0025,
        total_steps=steps,
        pct_start=0.08,
        div_factor=8.0,
        final_div_factor=10.0,
    )
    monitor.step("fit-" + str(seed))
    t = time.monotonic()
    details = []
    for j in range(1, steps + 1):
        pool = tt[(j - 1) % len(tt)]
        m = pool.shape[1]
        a = pool[torch.randint(len(pool), (batch,), device=device)]
        net.train()
        s = net(a)
        draw = s.flatten(1) @ maps[m]
        joint = F.cross_entropy(
            draw, torch.zeros(len(s), dtype=torch.long, device=device)
        )
        marg = (
            -s.diagonal(dim1=1, dim2=2).mean()
            + 0.5 * (s.logsumexp(1) + s.logsumexp(2)).mean()
        )
        loss = 0.63 * joint + 0.37 * marg + 0.00015 * s.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()
        sched.step()
        if j == 1 or j % interval == 0 or j == steps:
            stamp = monitor.step(str(seed) + "-" + str(j))
            row = dict(step=j, loss=float(loss.detach().item()), elapsed=stamp["wall"])
            if check is not None:
                row["development"] = check(net)
            details.append(row)
            print("CP", int(seed), "C", j, flush=True)
    monitor.step("fit complete")
    return save_model(net), dict(
        seed=seed,
        steps=steps,
        seconds=time.monotonic() - t,
        batch=batch,
        progress=details,
        parameters=sum(p.numel() for p in net.parameters()),
        samples=sum(map(len, tt)),
    )
