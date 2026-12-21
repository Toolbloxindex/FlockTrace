"""Train compact top-camera readers with no radio inputs."""

import time, argparse, sys
from pathlib import Path
import numpy as np
from landmark import (
    torch,
    meter,
    images,
    points,
    PROJECT,
    HERE,
    STORE,
    sha,
    read,
    save,
    fit,
    load_net,
    predict,
    gaps,
    describe,
)
from camera import P, INDEX_HASH, rows

FITS = {
    "color1": (False, 102787),
    "gray": (True, 556609),
    "shade": ("identity", 102787),
    "color2": (False, 678253),
}
STEPS = 1350
OUT = PROJECT / "cache" / "eye-train"
FILES = [
    "meter.py",
    "continuous/select_frames.py",
    "continuous/frames.json",
    "vision/frames.py",
    "continuous/camera.py",
    "continuous/landmark.py",
    "continuous/train_camera.py",
]


def sources():
    return {f: sha((PROJECT / f).read_bytes()) for f in FILES}


def run(device, dest, steps):
    assert not (
        set(r["stem"] for r in rows("learn")) & set(r["stem"] for r in rows("tune"))
    )
    dest.mkdir(exist_ok=True, parents=True)
    meter.prepare()
    watch = meter.Meter(780 if device == "cuda" else 12000, device)
    a = images("learn"), points("learn")
    b = images("tune"), points("tune")
    rep = dict(
        sources=sources(),
        models={},
        device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        inputs={
            k: sha((STORE / (k + ".json")).read_bytes()) for k in ("learn", "tune")
        },
        train=len(a[0]),
        validation=len(b[0]),
        torch=str(torch.__version__),
        numpy=str(np.__version__),
    )
    for tag, (gray, seed) in FITS.items():
        w, t = fit(a, b, seed, steps, device, gray, watch, batch=20, interval=225)
        path = dest / (tag + ".npz")
        with path.open("xb") as handle:
            np.savez_compressed(handle, **w)
        model = load_net(path, device, gray)
        xy, pk = predict(model, b[0], device)
        d = gaps(b[1], xy, gray)
        checks = describe(d)
        assert all(t["metrics"][-1][k] == v for k, v in checks.items())
        t.update(sha256=sha(path.read_bytes()))
        rep["models"][tag] = t
        print(tag, checks, round(t["elapsed"], 2), flush=True)
    rep["wall"] = watch.step("done")["wall"]
    rep["temperature"] = max(v["temperature"] for v in watch.points)
    rep["peak_reserve"] = max(v["reserved"] for v in watch.points)
    assert sources() == rep["sources"]
    save(dest / "training.json", rep)
    print(
        rep["wall"],
        rep["temperature"],
        rep["peak_reserve"],
        sha((dest / "training.json").read_bytes()),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a.add_argument("--out", type=Path, default=OUT)
    o = a.parse_args()
    run(o.device, o.out, STEPS)
