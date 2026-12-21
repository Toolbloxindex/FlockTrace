"""Screen for evidence that video adds to pose on the development partition only."""

from visual import (
    torch,
    fit,
    meter,
    save,
    sha,
    read,
    HERE,
    PROJECT,
    cast_items,
    all_logits,
    signed,
    load_model,
)
from observations import table, targets, effect, rate
from control import engineered, evaluate
import argparse, time
from pathlib import Path
import numpy as np

SEEDS = [105687, 68219, 932821]
MODES = ["clip", "motion", "still"]


def count(d):
    return float((np.sign(d) + 1).sum() * 0.5)


def summarize(margins):
    ml = ["cnn-" + k for k in MODES]
    g = {k: count(d) for k, d in margins.items()}
    combo = (margins["cnn-motion"] + margins["cnn-clip"]) * 0.5
    main = count(combo)
    strongest = max((v, k) for k, v in g.items() if k not in ml[:2])
    return dict(
        models=g,
        primary=main,
        n=len(combo),
        strongest=strongest[1],
        lead=(main - strongest[0]) / len(combo),
        advance=main >= 0.60 * len(combo) and main - strongest[0] >= 0.05 * len(combo),
    )


def run(device, out):
    out.mkdir(exist_ok=True, parents=True)
    if (out / "results.json").exists() or (out / "margins.npz").exists():
        raise FileExistsError(out)
    meter.prepare()
    watch = meter.Meter(720 if device == "cuda" else 24_000, device)
    d = table("train")
    t = table("tune")
    assert set(d["files"]).isdisjoint(t["files"])
    assert len(d["row"]) == 1600 and len(t["row"]) == 152
    y = targets(d, "train")
    test = targets(t, "tune")
    m = engineered(d)
    w = engineered(t)
    pred = evaluate(m, y, w)
    results = {k: effect(v, test) for k, v in pred.items()}
    print(
        "controls", len(results), "elapsed", watch.step("controls")["wall"], flush=True
    )
    a = cast_items(d["luma"], y)
    b = cast_items(t["luma"], test)
    models = []
    for mode in MODES:
        votes = []
        for seed in SEEDS:
            weights, r = fit(a, b, seed, 600, device, mode, watch, batch=24, period=50)
            fresh = load_model(weights, device, mode)
            scores = all_logits(fresh, torch.as_tensor(b, device=device))
            margin = signed(scores).cpu().numpy()
            assert (
                np.isfinite(margin).all()
                and int((margin > 0).sum()) == r["selected_hit"]
            )
            assert np.allclose(
                margin, -signed(scores.flip(-1)).cpu().numpy(), atol=2e-6
            )
            votes.append(margin.astype(float))
            name = mode + "-" + str(seed) + ".npz"
            with (out / name).open("xb") as handle:
                np.savez_compressed(handle, **weights)
            r["sha256"] = sha((out / name).read_bytes())
            r["filename"] = name
            models.append(r)
            print("fit", mode, seed, round(r["seconds"], 2), flush=True)
        results["cnn-" + mode] = np.mean(votes, axis=0)
    with (out / "margins.npz").open("xb") as h:
        np.savez_compressed(h, **results)
    obs = summarize(results)
    last = watch.step("done")
    save(
        out / "results.json",
        dict(
            models=models,
            scores=obs,
            elapsed=last["wall"],
            temperature=max(h["temperature"] for h in watch.points),
            peak_reserved=max(h["reserved"] for h in watch.points),
            device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
            input_sha={
                p: sha((HERE / (p + ".inputs.json")).read_bytes())
                for p in ("train", "tune")
            },
            margins_sha=sha((out / "margins.npz").read_bytes()),
        ),
    )
    check(out)


def check(out):
    doc = read(out / "results.json")
    assert doc["margins_sha"] == sha((out / "margins.npz").read_bytes())
    with np.load(out / "margins.npz", allow_pickle=False) as f:
        scores = summarize(dict(f))
    assert scores == doc["scores"]
    print(scores)
    print("elapsed", doc["elapsed"], "peak", doc["temperature"], doc["peak_reserved"])


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a.add_argument("--out", type=Path, default=PROJECT / "cache" / "silent-dev")
    a.add_argument("--check", action="store_true")
    x = a.parse_args()
    if x.check:
        check(x.out)
    else:
        run(x.device, x.out)
