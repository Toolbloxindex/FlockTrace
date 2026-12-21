"""Train the V33DA++ spectral branch only on the preregistered BP01 train and tune dates."""

import time, json, shutil
from pathlib import Path
import meter, source, tiles
from torch.optim.optimizer import register_optimizer_step_post_hook

out = Path("out")
out.mkdir()
seed = 297611
state = {"steps": 0, "pause": 0.03}
print("CP 0 C 0", flush=True)
source.fetch(True)
print("CP 0 C 1", flush=True)
shutil.copyfile("frozen/calibration.json", "cache/calibration.json")
tiles.make()
print("CP 0 C 2", flush=True)


def pace(optimizer, args, kwargs):
    state["steps"] += 1
    i = state["steps"]
    if i % 16 == 0:
        meter.torch.cuda.synchronize()
        temp = meter.health()["temperature"]
        if temp >= 74:
            raise RuntimeError("resource stop")
        state["pause"] = (
            0.030
            if temp < 58
            else 0.056
            if temp < 64
            else 0.13
            if temp < 68
            else 0.275
            if temp < 71
            else 0.46
        )
        if temp >= 70:
            time.sleep(min(16.0, 2.0 * (temp - 68)))
        if i % 64 == 0:
            print(f"CP {i} C {temp:.1f}", flush=True)
    time.sleep(state["pause"])


handle = register_optimizer_step_post_hook(pace)
try:
    tiles.train("device", seed, 700, "cuda")
    result = source.CACHE / "device"
    (result / "weights.npz").rename(out / "final.npz")
    meta = json.loads((result / "training.json").read_bytes())
    meta["program"] = {
        k: source.sha(Path(k))
        for k in [
            "source.py",
            "sources.json",
            "split.py",
            "arrival.py",
            "evidence.py",
            "meter.py",
            "tiles.py",
            "frozen/calibration.json",
        ]
    }
    meta["paced"] = True
    meta["charged_download_bytes"] = sum(
        json.loads(line)["bytes"]
        for line in Path("cache/transport.jsonl").read_text().splitlines()
    )
    source.save(out / "training.json", meta)
finally:
    handle.remove()
if state["steps"] != meta["steps"]:
    raise ValueError("incomplete training")
print(
    f"Training complete {meta['sha256']} {meta['steps_trace'][-1]['wall']:.3f}",
    flush=True,
)
