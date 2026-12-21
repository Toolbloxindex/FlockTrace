"""Cross-check every interactive replay location from the underlying signals."""

from cases import (
    HERE,
    PROJECT,
    CLIPS,
    SAMPLES,
    measurements,
    arrays,
    read,
    save,
    np,
    Path,
    sys,
)
import argparse

sys.path.insert(0, str(PROJECT / "reviewwhere"))
from independent import forward


def positions():
    clips = read(CLIPS)
    reply = {}
    for k in [1, 2, 5]:
        keys = {v["video_path"] for v in clips if v["k"] == k}
        anchors = arrays(SAMPLES / f"learn-{k}.npz")["nodes"].astype("d")
        for path, fields in measurements(k, keys):
            i, day, x, p, top, back = fields
            out = forward(k, "both", x, anchors)
            reply[path] = out.round(6).tolist()
    assert len(reply) == len(clips)
    return [
        dict(id=Path(t["audio_path"]).stem, estimate=reply[t["video_path"]])
        for t in clips
    ]


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--record", action="store_true")
    opt = a.parse_args()
    f = HERE / "replay.json"
    got = positions()
    if opt.record:
        save(f, got)
    old = read(f)
    assert len(got) == len(old) == 9
    for v, z in zip(got, old):
        assert v["id"] == z["id"] and np.allclose(
            v["estimate"], z["estimate"], atol=1.0e-5, rtol=0.0
        )
    print("Independent positions", sum(np.array(v["estimate"]).size // 3 for v in got))
