"""Report array counts without reading reference, provenance or caller labels."""

from pathlib import Path
import sys
import numpy as np
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from split import select, decode, Sample, inputs


def all_inputs(part):
    if part != "bp05":
        yield from inputs(part)
        return
    for t in select(part, ["audio", "keypoints_3d"]):
        a = decode(t["audio"])
        p = decode(t["keypoints_3d"])
        assert a.ndim == 2 and a.shape[0] == 5 and np.isfinite(a).all()
        assert p.ndim == 4 and p.shape[1:] == (4, 5, 3)
        yield Sample(a, p)


if __name__ == "__main__":
    c = Counter()
    for x in all_inputs("bp05"):
        c[
            (
                x.poses.shape[1:],
                x.audio.shape[0],
                int(np.sum(np.abs(x.poses).sum((0, 2, 3)) > 0)),
            )
        ] += 1
    print("Pose shape after time, microphone count, nonzero candidate slots", c)
    assert c == {((4, 5, 3), 5, 4): 33}
