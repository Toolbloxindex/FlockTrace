"""Run the exploratory August 1 comparison on an NVIDIA GPU."""

from antenna import *
from lookup import *
from neighborhoods import *

dev = cached(DATE[1][0])
eva = cached(DATE[1][1])
a, _ = packet(dev, 1, True)
b, y = packet(eva, 1, False)
monitor = meter.Meter(360, "cuda")
for k in ("both", "power", "phase"):
    train = training(a, k)
    v, bas = block(a, b, k, True)
    print(
        k,
        train.shape,
        v.shape,
        round(correct(bas["oriented16"], y, 1).all(1).mean(), 3),
    )
    zz = torch.as_tensor(v, device="cuda")

    def check(net):
        s = logits(net, zz).detach().cpu().numpy()
        z = correct(s, y, 1)
        return round(z.mean(), 4), round(z.all(1).mean(), 4)

    w, d = learn([train], 560107, 650, "cuda", monitor, check=check, interval=100)
    print(
        k,
        d["parameters"],
        round(d["seconds"], 2),
        [u["development"] for u in d["progress"]],
        flush=True,
    )
    model = load_model(w, "cuda")
    print(check(model))
print("wall", monitor.points[-1]["wall"], max(x["temperature"] for x in monitor.points))
