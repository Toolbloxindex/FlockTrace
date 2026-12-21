"""Recompute the silent video screen from the stored margins without media or PyTorch."""

from pathlib import Path
import numpy as np
import hashlib, json

HERE = Path(__file__).resolve().parent


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def verify():
    p = HERE / "screen"
    x = json.loads((p / "results.json").read_bytes())
    for k in ("train", "tune"):
        assert sha(HERE / (k + ".inputs.json")) == x["input_sha"][k]
    assert sha(p / "margins.npz") == x["margins_sha"]
    score = x["scores"]
    n = score["n"]
    assert n == 76

    def tally(d):
        assert np.isfinite(d).all() and d.shape == (76,)
        return float((d > 0).sum() + 0.5 * (d == 0).sum())

    with np.load(p / "margins.npz", allow_pickle=False) as data:
        tally_map = {k: tally(s) for k, s in data.items()}
        assert len(tally_map) == 22 and tally_map == score["models"]
        candidate = tally(data["cnn-clip"] + data["cnn-motion"])
    other = max(
        (v, k) for k, v in tally_map.items() if k not in ["cnn-clip", "cnn-motion"]
    )
    assert (
        score["strongest"] == other[1]
        and score["primary"] == candidate
        and (candidate - other[0]) / n == score["lead"]
    )
    go = candidate / n >= 0.60 and score["lead"] >= 0.05
    assert go == score["advance"]
    for spec in x["models"]:
        e = max(
            spec["metrics"], key=lambda t: t["tune_hit"] / n - 0.18 * t["tune_loss"]
        )
        assert e["step"] == spec["choice"] and e["tune_hit"] == spec["selected_hit"]
        assert sha(p / spec["filename"]) == spec["sha256"]
    print("GO" if go else "STOP", candidate, n, other, round(score["lead"], 6))


if __name__ == "__main__":
    verify()
