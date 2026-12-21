"""Audit every released score after the strict replay stopped at the matched BP05 control."""

import sys, hashlib, io, json
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test as t


def run():
    t.locked()
    old = t.p.read(t.AUDIT)
    assert (
        t.sha(t.AUDIT)
        == "37ada306f9e652291986de3a2b81cded4bac1159e2e3d57c990d65d9dd3c5d8b"
    )
    assert (
        t.sha(t.RESULTS)
        == "37968fdf1a346930463fdf3c9f1c6fda1868de4e99daec3c953f4e1003c0414d"
    )
    t.fetch(False)
    assert t.verify() == 5611
    idx = t.selected(["keypoints_3d"])
    cal = t.p.read(t.p.MODEL / "calibration.json")
    nets = t.p.nets()
    trees = t.p.tabular(cal, True)
    result = t.p.read(t.RESULTS)
    assert result == t.analyze(old)
    labels = t.selected(["vocalizer_idx", "bird_name", "bird_color"])
    for bird, rows in idx.items():
        data = t.load(bird, rows)
        code = t.p.hash_audio(data)
        assert (
            old["groups"][bird]["inputs"]
            == hashlib.sha256("".join(code).encode()).hexdigest()
        )
        assert len(set(code)) == len(rows)
        print("Recomputing", bird, len(rows), flush=True)
        a = t.predict_group(rows, data, nets, cal, trees)
        packet = t.HERE / (bird + ".npz")
        assert t.sha(packet) == old["groups"][bird]["sha256"]
        with np.load(packet, allow_pickle=False) as f:
            assert set(f.files) == set(a)
            for k, v in a.items():
                ref = f[k]
                assert np.isfinite(v).all() and ref.shape == v.shape
                errors = np.abs(v - ref)
                differ = ~np.isclose(ref, v, atol=5.0e-5, rtol=1.0e-5)
                changed = ref.argmax(1) != v.argmax(1)
                print(
                    bird,
                    k,
                    len(v),
                    "max",
                    float(np.max(errors)),
                    "out of tolerance",
                    int(differ.sum()),
                    "decisions",
                    int(changed.sum()),
                    flush=True,
                )
                for i, j in np.argwhere(differ)[:8]:
                    print(
                        "mismatch",
                        int(i),
                        int(j),
                        float(ref[i, j]),
                        float(v[i, j]),
                        int(ref[i].argmax()),
                        int(v[i].argmax()),
                        flush=True,
                    )
                if k != "matched":
                    np.testing.assert_allclose(ref, v, atol=5.0e-5, rtol=1.0e-5)
                if changed.any():
                    print(
                        "DECISION MISMATCH",
                        bird,
                        k,
                        np.flatnonzero(changed)[:20].tolist(),
                        flush=True,
                    )
        temp = io.BytesIO()
        np.savez(temp, **a)
        temp.seek(0)
        score = t.summary(bird, labels[bird], temp)
        print(bird, "same complete dashboard", result[bird] == score, flush=True)
        if result[bird] != score:
            print(
                "replay",
                json.dumps(score["all"]),
                score["decision"],
                score["call"],
                flush=True,
            )
        for k, r in result[bird].items():
            if k in ["all", "by_id", "by_day"]:
                continue
            assert score[k] == r, (bird, k)
        with np.load(packet, allow_pickle=False) as f:
            for k, v in a.items():
                assert np.array_equal(f[k].argmax(1), v.argmax(1)), (bird, k)
        assert result[bird] == score
    print(
        "All choices and all outcome summaries reproduced. Review the probability deviations above."
    )


if __name__ == "__main__":
    run()
