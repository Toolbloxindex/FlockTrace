"""Run spatially weighted proposals on the BP01 development subset."""

import argparse
from field import meter, Space, loadcal, restore, read, ROOT, infer, dense
from paired import snippets, clock
from matches import show, collect, rate
from mirror import read as audio
import numpy as np


def scores(data, budget):
    keys = list(data[0][0])
    rows = {}
    for k in keys:
        v = [rate(fc[k], c, t, budget) for fc, c, t in data]
        rows[k] = {tag: sum(r[tag] for r in v) for tag in v[0]}
    print("K", budget, "reference", rows[keys[0]]["n"])
    for how in ["joint", "fine"]:
        print("sort", how)
        for k, r in sorted(rows.items(), key=lambda kv: -kv[1][how])[:8]:
            print(k, *[r[z] for z in ("joint", "fine", "core", "time")])
    return rows


def main(device):
    meter.prepare()
    stats = meter.Meter(390, device)
    m = Space(loadcal(), device)
    model = restore(ROOT.parent / "cache" / "probe-field.npz", device)
    y = read(ROOT / "development.json")
    ref = snippets("tune", read(ROOT / "anchors.json")["cases"]["tune"])
    rows = []
    for i, (j, raw) in enumerate(audio("tune")):
        c = clock(raw, *ref[j])
        x = m.observe(raw)
        a, _ = infer(m, model, x)
        v = dense(m, model, x)
        assert not set(v).intersection(a)
        rows.append(({**a, **v}, c, y["tune"][str(j)]))
        if i % 10 == 0:
            print(i, stats.step(str(i))["wall"], flush=True)
    for n in [12, 6, 3]:
        scores(rows, n)
    print(stats.step("readout"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    main(p.parse_args().device)
