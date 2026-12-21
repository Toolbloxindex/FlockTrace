"""Evaluate the independent spectral training on the original temporal pilot."""

from pathlib import Path
import sys
import argparse
import numpy as np
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import pilot
from pilot import ROOT, guard, read, sha, torch, inputs, labels, Sample, shuffle
from source import save
import tiles


def run():
    guard()
    trained = read(HERE / "training.json")
    assert trained["seed"] == 297611
    assert trained["steps"] == 700 and trained["charged_download_bytes"] == 347522715
    assert sha(HERE / "weights.npz") == trained["sha256"]
    for name, h in trained["program"].items():
        assert name in read(pilot.LOCK) and h == sha(ROOT / name)
    model = tiles.loadnet(HERE / "weights.npz")
    cal = read(pilot.MODEL / "calibration.json")
    rows = list(inputs("pilot"))
    saved = read(ROOT / "pilot/predictions.json")
    assert (
        saved["audio_digest"]
        == pilot.hashlib.sha256("".join(pilot.hash_audio(rows)).encode()).hexdigest()
    )
    tests = dict(
        correct=rows,
        unrelated=shuffle(rows, 150932),
        reversed=[Sample(s.audio[::-1], s.poses) for s in rows],
    )
    out = {}
    for name, data in tests.items():
        x = tiles.build(data, cal)
        v = tiles.logits(model, torch.from_numpy(x)).numpy()
        out[name] = v
    y = labels("pilot")
    baseline = np.array(saved["scores"]["tile"])
    tab = np.array(saved["scores"]["matched"])
    assert len(y) == 330
    acc = {
        k: float((v.argmax(1) == y).mean())
        for k, v in (out | {"local": baseline, "matched": tab}).items()
    }
    tests = dict(
        accuracy=acc["correct"] >= 0.80,
        gap=abs(acc["correct"] - acc["local"]) < 0.05,
        shuffle=acc["correct"] - acc["unrelated"] >= 0.08,
    )
    return dict(
        accuracy=acc,
        tests=tests,
        decision="PASS" if all(tests.values()) else "STOP",
        rows=len(y),
        agreement=float(np.mean(baseline.argmax(1) == out["correct"].argmax(1))),
        choice={k: v.argmax(1).tolist() for k, v in out.items()},
        posterior=softmax(out["correct"].astype(float), 1).round(6).tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    k = p.add_mutually_exclusive_group(required=True)
    k.add_argument("--check", action="store_true")
    k.add_argument("--record", action="store_true")
    a = p.parse_args()
    v = run()
    file = HERE / "scores.json"
    if a.record:
        assert not file.exists()
        save(file, v)
    u = read(file)
    np.testing.assert_allclose(v.pop("posterior"), u.pop("posterior"), atol=5.0e-5)
    assert u == v
    print(v["accuracy"], v["agreement"], v["tests"], v["decision"], sha(file))
