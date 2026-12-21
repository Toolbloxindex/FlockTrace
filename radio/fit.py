"""Train three radio-to-pose scorers and two matched single-modality families."""

from pathlib import Path
import argparse, sys
import numpy as np
from antenna import HERE, PROJECT, DATE, sha, read, cached, save
from lookup import packet, training, KINDS
from neighborhoods import learn, meter, torch, load_model, logits

sys.path.insert(0, str(PROJECT / "stream"))
from ordinary import get, MANIFEST

FILES = [
    "meter.py",
    "stream/ordinary.py",
    "stream/main.json",
    "radio/antenna.py",
    "radio/lookup.py",
    "radio/neighborhoods.py",
    "radio/fit.py",
]
SEEDS = [221109, 77123, 613921]
STEPS = 280


def sources():
    return {f: sha((PROJECT / f).read_bytes()) for f in FILES}


def key(kind, seed):
    return kind + "-" + str(seed) + ".npz"


def digest(bank):
    h = b"".join(
        np.ascontiguousarray(bank[k], dtype="<f4").tobytes()
        for k in ["pos", "axis", "radio"]
    )
    return sha(h + ("\n".join(bank["file"])).encode())


def start(fetch):
    size = 0
    if fetch:
        assert (
            MANIFEST["source"] == "https://huggingface.co/datasets/songbirdini/v33da"
            and MANIFEST["revision"] == "d8c4d256864474d1d58810c25ac9c9c4b01d8db2"
        )
        for i, r in enumerate(MANIFEST["files"]):
            assert r["name"] == f"v33da-{i:05d}.parquet"
            size += r["size"]
            if size > 220_000_000:
                raise RuntimeError("metadata cap")
            get(r)
            if i % 5 == 0:
                print("CP", 999, "C", i, flush=True)
    data = cached(DATE[1][0])
    bank, _ = packet(data, 1, True)
    assert len(bank["file"]) == 2195 and len(set(bank["file"])) == 55
    return bank, size


def learn_family(out, device, fetch, stamp, deadline):
    out.mkdir(exist_ok=True, parents=True)
    if any(
        (out / f).exists()
        for f in ["summary.json"] + [key(k, s) for k in KINDS for s in SEEDS]
    ):
        raise FileExistsError("prior model")
    meter.prepare(SEEDS[0])
    monitor = meter.Meter(deadline, device)
    bank, size = start(fetch)
    mark = digest(bank)
    assert mark == stamp
    info = dict(
        calibration=mark,
        loaded=size,
        source=sources(),
        models={},
        hardware=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        python=sys.version.split()[0],
        numpy=str(np.__version__),
        torch=str(torch.__version__),
    )
    for k in KINDS:
        monitor.step(k)
        design = training(bank, k)
        for seed in SEEDS:
            name = key(k, seed)
            weights, r = learn(
                [design], seed, STEPS, device, monitor, batch=160, interval=70
            )
            path = out / name
            with path.open("xb") as f:
                np.savez_compressed(f, **weights)
            assert path.stat().st_size <= 140000
            frozen = load_model(np.load(path, allow_pickle=False), device)
            with torch.no_grad():
                s = logits(frozen, torch.as_tensor(design, device=device))
            r["calibration_hit"] = int(
                (s.argmax(-1) == torch.arange(4, device=device)).all(-1).sum().item()
            )
            r["sha256"] = sha(path.read_bytes())
            r["kind"] = k
            info["models"][name] = r
            del frozen, s
        del design
    t = monitor.step("done")
    info.update(
        seconds=t["wall"],
        temperature=max(p["temperature"] for p in monitor.points),
        memory=max(p["reserved"] for p in monitor.points),
    )
    assert sources() == info["source"] and len(info["models"]) == 9
    p = out / "summary.json"
    save(p, info)
    print(
        "Training complete", sha(p.read_bytes()), round(info["seconds"], 3), flush=True
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--fetch", action="store_true")
    a.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a.add_argument("--stamp", action="store_true")
    a.add_argument("--out", type=Path, default=PROJECT / "cache" / "radio-refit")
    args = a.parse_args()
    if args.stamp:
        print(digest(start(False)[0]))
    else:
        learn_family(
            args.out,
            args.device,
            args.fetch,
            read(HERE / "train.lock.json")["input"],
            1800 if args.device == "cuda" else 7200,
        )
