"""Localize the largest observed score discrepancy without changing the audit pipeline."""

import sys
import numpy as np
from inputs import Path, batch, read, save
from replay import network, extract, TILES


def compare(root):
    q = read(Path("replay_bp02.json"))
    j = q["checks"]["tile"]["row_at_max"]
    cal = read(root / "frozen/calibration.json")
    ref = read(root / "transfer/predictions.json")["bp02"]["scores"]
    r = next(
        r
        for i, r in enumerate(batch(root, "bp02", ["audio", "keypoints_3d"]))
        if i == j
    )
    trace = [dict(matrix=key) for key in [False, True]]
    maps = [extract(r["audio"], r["keypoints_3d"], cal, trace=t)[3] for t in trace]
    changed = np.argwhere(trace[0]["other"] != trace[1]["other"])
    out = dict(index=j, count=len(changed), top_gaps=[], logit_difference={})
    for a, b, c in changed:
        rest = np.delete(trace[0]["strength"][a, b], c)
        out["top_gaps"].append(float(np.ptp(rest)))
    for k in TILES:
        with np.load(root / ("frozen/" + k + "/weights.npz"), allow_pickle=False) as t:
            z = network(dict(t), 3, np.concatenate(maps))
        out["logit_difference"][k] = abs(z - np.array(ref[k][j])).max(axis=1)
    print(out)
    save("rounding", out)


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
