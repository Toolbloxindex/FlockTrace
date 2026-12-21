"""Audio-only forecast bench. No held reference poses or interval tables are used here."""

from pathlib import Path
import sys, time, json, hashlib, argparse
import numpy as np
from field import (
    ROOT,
    meter,
    torch,
    read,
    Space,
    loadcal,
    build,
    archive,
    restore,
    labelled,
    infer,
    STEP,
    K,
)
from raw import extract, windows, alignment, traffic
from source import save, sha
from torch.optim.optimizer import register_optimizer_step_post_hook

DEFAULT_SEED = 879313
UPDATES = 1250
PROGRAM = [
    "source.py",
    "sources.json",
    "split.py",
    "meter.py",
    "frozen/calibration.json",
    "stream/anchors.json",
    "stream/nearby.json",
    "stream/field.py",
    "stream/paired.py",
    "stream/trees.py",
    "stream/raw.py",
    "stream/run.py",
]


def hashcode():
    return {f: sha(ROOT.parent / f) for f in PROGRAM}


class Limits:
    def __init__(self, device, deadline, pace):
        self.pace = pace
        self.i = 0
        self.wait = 0.02 if pace else 0
        self.stats = meter.Meter(deadline, device)
        self.last = 0.0

    def mark(self, n, v, check=False):
        print("CP", int(n), "C", round(float(v), 3), flush=True)
        if check:
            rec = self.stats.step(str(n))
            t = rec["temperature"]
            if self.pace:
                self.wait = (
                    0.016
                    if t < 57
                    else 0.045
                    if t < 63
                    else 0.10
                    if t < 68
                    else 0.25
                    if t < 70
                    else 0.47
                )
                if t >= 70:
                    time.sleep(min(14.0, 2 * (t - 68)))
            self.last = time.monotonic()

    def throttle(self):
        if self.wait > 0:
            time.sleep(self.wait)

    def step(self, *args):
        self.i += 1
        if self.i % 40 == 0:
            self.mark(20000 + self.i, self.stats.points[-1]["temperature"], True)
        self.throttle()


def teach(space, checks, guard, steps, seed):
    labels = read(ROOT / "nearby.json")
    batches = {}
    assert set(labels) == {"train", "tune"}
    for part in ("train", "tune"):
        anchor = alignment(part, checks)
        records = []
        for i, (j, raw) in enumerate(windows(part, checks)):
            obs = space.observe(raw)
            records.append(labelled(obs, anchor[j], labels[part][str(j)]))
            if i % 60 == 0:
                guard.mark(30, i, True)
            guard.throttle()
        batches[part] = records
    assert [len(batches[k]) for k in ("train", "tune")] == [762, 105]

    def progress(step, t):
        guard.mark(30000 + step, t["mm"], True)

    h = register_optimizer_step_post_hook(guard.step)
    try:
        net, stats = build(
            space, batches["train"], batches["tune"], steps, seed, progress
        )
    finally:
        h.remove()
    assert guard.i == steps
    return net, stats


def forecasts(space, net, clips, guard):
    records = []
    ids = []
    lengths = []
    for i, (j, wav) in enumerate(clips):
        raw = space.observe(wav)
        by, _ = infer(space, net, raw)
        # Re-evaluate the exact algorithm on reversed microphones.
        swap, _ = infer(space, net, space.observe(wav[::-1].copy()))
        by["reverse"] = swap["learn_field"]
        if i % 16 == 0:
            guard.mark(40, i, True)
        records.append(by)
        ids.append(j)
        lengths.append(wav.shape[1])
        guard.throttle()
    return dict(
        ids=np.array(ids, dtype=np.int32),
        lengths=np.array(lengths, dtype=np.int32),
        **{k: np.stack([r[k] for r in records]) for k in records[0]},
    )


def cut(batch, clocks):
    # This operation attaches timing references only after all hypotheses are produced.
    batch["origin"] = np.asarray([clocks[j] for j in batch["ids"]])
    for k, data in batch.items():
        if k not in ("ids", "origin", "lengths"):
            assert data.shape == (len(batch["ids"]), K, 4) and data.dtype == np.int16
            assert (data[:, :, 0] >= 0).all()
            assert np.all(data[:, :, 0].astype(int) * STEP < batch["lengths"][:, None])
    return batch


def commit(path, values):
    assert not path.exists()
    np.savez_compressed(path, **values)
    return sha(path)


def run(
    tag,
    out,
    device,
    online=False,
    pace=False,
    limit=3000,
    seed=DEFAULT_SEED,
    steps=UPDATES,
    weights=None,
):
    if not __debug__:
        raise RuntimeError("do not disable assertions")
    assert tag in ("pilot", "bp02")
    if tag == "bp02":
        assert weights is not None
    tags = ["train", "tune", tag] if weights is None else [tag]
    out.mkdir(exist_ok=False, parents=True)
    guard = Limits(device, limit, pace)
    guard.mark(1, 0, True)
    started = time.monotonic()
    code = hashcode()
    checks = extract(tags, online, guard.mark)
    guard.mark(15, len(checks), True)
    downloaded = time.monotonic()
    meter.prepare(seed)
    space = Space(loadcal(), device)
    if weights is None:
        net, info = teach(space, checks, guard, steps, seed)
        weights = out / "final.npz"
        archive(weights, net)
    else:
        info = dict(checkpoint=sha(weights))
    guard.mark(33, steps, True)
    net = restore(weights, device)
    trained = time.monotonic()
    values = forecasts(space, net, windows(tag, checks), guard)
    guard.mark(44, len(values["ids"]), True)
    result = cut(values, alignment(tag, checks))
    pieces = np.array_split(np.arange(len(result["ids"])), 1 if tag == "pilot" else 3)
    packets = {}
    for i, index in enumerate(pieces):
        f = out / f"calls{i}.npz"
        packets[f.name] = commit(f, {k: v[index] for k, v in result.items()})
    last = guard.stats.step("end")
    clock = time.monotonic()
    meta = dict(
        part=tag,
        sha256=sha(weights),
        packets=packets,
        seed=seed,
        steps=guard.i,
        training=info,
        charged_download_bytes=traffic(),
        program=code,
        steps_trace=guard.stats.points,
        n=len(result["ids"]),
        n_source=len(checks),
        input_digest=hashlib.sha256(
            json.dumps(checks, sort_keys=True).encode()
        ).hexdigest(),
        seconds=dict(
            acquisition=downloaded - started,
            training=trained - downloaded,
            inference=clock - trained,
            total=clock - started,
        ),
        hardware=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        numpy=np.__version__,
        torch=str(torch.__version__),
        python=sys.version.split()[0],
    )
    assert code == hashcode()
    save(out / "training.json", meta)
    print(f"Training complete {meta['sha256']} {last['wall']:.3f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=["pilot", "bp02"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--weights", type=Path)
    p.add_argument("--pace", action="store_true")
    a = p.parse_args()
    run(a.part, a.output, a.device, a.fetch, a.pace, limit=14400, weights=a.weights)
