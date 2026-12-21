"""Shared scorer for propagation-delay evidence on each proposed trajectory."""

from meter import Meter, torch, prepare
from torch import nn
from torch.nn import functional as F
import numpy as np
from source import CACHE, save, sha
from controls import cached
from split import labels


def block(cin, cout, k=3, stride=1, pad=1):
    return nn.Sequential(
        nn.Conv1d(cin, cout, k, stride, pad, bias=False),
        nn.BatchNorm1d(cout),
        nn.SiLU(),
    )


def spatial(cin, cout, width=3, d=1):
    return nn.Sequential(
        nn.Conv2d(
            cin, cout, (3, width), stride=(1, d), padding=(1, width // 2), bias=False
        ),
        nn.BatchNorm2d(cout),
        nn.SiLU(),
    )


class DelayNet(nn.Module):
    def __init__(self, width=28, aux=True):
        super().__init__()
        self.aux = aux
        w = width
        self.beam = nn.Sequential(
            spatial(24, w, 5),
            spatial(w, w, 5, 2),
            spatial(w, w, 3, 2),
            spatial(w, w, 3, 2),
        )
        self.cue = block(29, 18)
        self.time = nn.Sequential(
            block(w * 2 + 18 + 4, 64), block(64, 48), nn.Dropout(0.10)
        )
        self.compete = nn.Sequential(block(96, 48), block(48, 48), block(48, 32))
        self.final = nn.Sequential(
            nn.Linear(32 * 5 + (28 if aux else 0), 64),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 1),
        )

    def forward(self, fields, chan, geo):
        # All cameras share a 3D frame. Audio energy and correlation change over time.
        n, b, t = fields.shape[:3]
        z = fields.reshape(n * b, t, 2, 10, 15)
        avg = z.mean(3)
        spread = (z.square().mean(3) + 1e-6).sqrt()
        x = torch.cat((z.flatten(2, 3) * 10, avg * 25, spread * 12), dim=2).permute(
            0, 2, 1, 3
        )
        x = self.beam(x).transpose(-1, -2).reshape(n * b, -1, t)
        c = self.cue(chan.reshape(n * b, t, -1).transpose(1, 2))
        # Positive near the offset and negative near the onset.
        phase = torch.linspace(-1, 1, t, device=x.device)
        g = torch.stack(
            (phase, phase.abs(), torch.cos(phase * 3.14), torch.sin(phase * 3.14)), 0
        ).expand(n * b, -1, -1)
        h = self.time(torch.cat([x, c, g], 1)).reshape(n, b, -1, t)
        f = torch.cat((h, h - h.mean(1, keepdim=True)), 2)
        s = self.compete(f.flatten(0, 1))
        v = torch.cat(
            [
                s.mean(2),
                s.amax(2),
                s[:, :, :6].mean(2),
                s[:, :, 6:-6].mean(2),
                s[:, :, -6:].mean(2),
            ],
            1,
        )
        if self.aux:
            v = torch.cat([v, geo.flatten(0, 1).clamp(-4, 4)], 1)
        return self.final(v).reshape(n, b)


def to_torch(x, device):
    return tuple(
        torch.from_numpy(np.ascontiguousarray(x[k])).to(device)
        for k in ("fields", "chan", "geo")
    )


def state(net):
    return {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}


def loadnet(file, device, aux=True):
    m = DelayNet(aux=aux).to(device)
    with np.load(file, allow_pickle=False) as z:
        m.load_state_dict({k: torch.from_numpy(v) for k, v in z.items()})
    return m.eval()


@torch.no_grad()
def infer(m, X):
    m.eval()
    return torch.cat(
        [m(*(x[u : u + 32] for x in X)) for u in range(0, len(X[0]), 32)], 0
    )


def train(tag, seed, aux=True, steps=800, device="cuda"):
    assert tag.replace("-", "").isalnum()
    directory = CACHE / tag
    directory.mkdir(exist_ok=True)
    guard = Meter(360, device)
    prepare(seed)
    print(
        tag,
        seed,
        "device",
        torch.cuda.get_device_name(0) if device == "cuda" else device,
        flush=True,
    )
    m = DelayNet(aux=aux).to(device)
    train = to_torch(cached("train"), device)
    yt = torch.from_numpy(labels("train")).long().to(device)
    val = to_torch(cached("tune"), device)
    yv = torch.from_numpy(labels("tune")).long().to(device)
    print([x.shape for x in train], flush=True)
    b = 40
    record = dict(
        seed=seed,
        n_params=sum(v.numel() for v in m.parameters()),
        aux=aux,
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
        fields, chan, geo = (x[ix] for x in train)
        if it % 3 != 0:
            # Drop entire microphone pairs in all candidates and both bands.
            mask = torch.rand(b, 1, 1, 1, 10, 1, device=device) > 0.12
            fields = fields * mask
            fields = fields + torch.randn_like(fields) * 0.005
        gain = torch.rand(b, 1, 1, 1, 1, 1, device=device) * 0.4 + 0.8
        logits = m(fields * gain, chan, geo)
        loss = F.cross_entropy(logits, yt[ix], label_smoothing=0.04)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2)
        opt.step()
        schedule.step()
        if (it + 1) % 50 == 0 or it + 1 == steps:
            guard.step(it + 1)
            pred = infer(m, val)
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
                top = state(m)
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
    p.add_argument("tag")
    p.add_argument("--seed", type=int, default=540193)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--plain", action="store_true")
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()
    train(a.tag, a.seed, not a.plain, a.steps, "cpu" if a.cpu else "cuda")
