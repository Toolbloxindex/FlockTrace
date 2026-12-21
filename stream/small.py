"""BP01 development rehearsal. No held audio or targets."""

import argparse, time
from field import (
    ROOT,
    read,
    Space,
    loadcal,
    build,
    archive,
    restore,
    labelled,
    infer,
    meter,
    HZ,
)
from mirror import read as audio
from paired import snippets, clock
from matches import show, collect
import numpy as np


def run(opt):
    a = read(ROOT / "anchors.json")["cases"]
    y = read(ROOT / "development.json")
    extra = read(ROOT / "nearby.json")
    stats = meter.Meter(390, opt.device)
    m = Space(loadcal(), opt.device)
    batches = {}
    trials = []
    checks = []
    for part in ("train", "tune"):
        ref = snippets(part, a[part])
        b = []
        for i, (j, raw) in enumerate(audio(part)):
            t = clock(raw, *ref[j])
            obs = m.observe(raw)
            targets = y[part][str(j)]
            b.append(labelled(obs, t, extra[part][str(j)]))
            checks.append([j, raw.shape[1], t, len(targets)])
            if part == "tune":
                trials.append((obs, t, targets))
            if opt.limit > 0 and i + 1 >= opt.limit:
                break
        batches[part] = b
        print(
            part,
            len(b),
            len(checks),
            sum(len(r["ref"]) for r in b),
            stats.step(part)["wall"],
            flush=True,
        )

    def progress(step, t):
        r = stats.step(str(step))
        print(step, t, round(r["wall"], 2), r["temperature"], flush=True)

    model, log = build(
        m, batches["train"], batches["tune"], opt.steps, opt.seed, progress
    )
    p = ROOT.parent / "cache" / "probe-field.npz"
    archive(p, model)
    print("chosen", log["steps"], p.stat().st_size)
    again = restore(p, opt.device)
    r = collect([(infer(m, again, o)[0], c, t) for o, c, t in trials])
    show(r)
    print(stats.step("readout"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--seed", type=int, default=483907)
    p.add_argument("--limit", type=int, default=0)
    run(p.parse_args())
