"""Development only. Reuse the two previously scored single-caller subsets."""

from pathlib import Path
import sys, io, json, warnings
import numpy as np
from scipy.io import wavfile
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT / "bench"))
from measure import packet, expand
from capture import SHORT, sha

OUT = PROJECT / "cache" / "studio"
SOURCE = PROJECT / "single"
RAW = PROJECT / "cache" / "ordinary"


def read(p):
    return json.loads(p.read_bytes())


def make(part, device):
    bird = "juvExpBP0" + str(part)
    assert part in (2, 5)
    files = read(SOURCE / "files.json")[bird]["files"]
    rows = []
    for spec in SHORT["files"]:
        p = RAW / spec["name"]
        assert sha(p.read_bytes()) == spec["sha256"]
        rows += pq.read_table(
            p,
            columns=[
                "audio_path",
                "video_stem",
                "date",
                "keypoints_3d",
                "vocalizer_idx",
            ],
            filters=[("audio_path", "in", list(files))],
            use_threads=False,
        ).to_pylist()
    assert len(rows) == len(files) == (1363 if part == 2 else 4248)
    p = OUT / f"old{part}.npz"
    groups = []
    positions = []
    poses = []
    for a in range(0, len(rows), 150):
        take = rows[a : a + 150]
        batch = []
        for j, r in enumerate(take, a):
            n, h = files[r["audio_path"]]
            b = (RAW / "waves" / h).read_bytes()
            assert sha(b) == h
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", wavfile.WavFileWarning)
                rate, w = wavfile.read(io.BytesIO(b))
            assert w.shape[1] == 5 and rate == 24414
            pose = np.load(io.BytesIO(r["keypoints_3d"]), allow_pickle=False)
            batch.append((j, w.T.copy(), pose, w.shape[0]))
            positions.append(
                np.median(0.65 * pose[:, :, 0] + 0.35 * pose[:, :, 1], axis=0)
            )
            poses.append(np.median(pose, axis=0))
        groups.append(packet(batch, device))
    d = {k: np.concatenate([g[k] for g in groups]) for k in groups[0]}
    y = np.array([r["vocalizer_idx"] for r in rows])
    z = read(SOURCE / "results.json")[bird]
    assert int(np.sum(d["ref"][:, 5] == y)) == z["all"]["correct"]["srp_beak"]
    checks = dict(
        days=np.array([r["date"] for r in rows]),
        files=np.array([r["video_stem"] for r in rows]),
        y=y,
        pos=np.array(positions),
        markers=np.array(poses),
        cc=expand(d),
        rms=d["rms"],
        level=d["level"],
        ref=d["ref"],
    )
    OUT.mkdir(exist_ok=True, parents=True)
    np.savez(p, **checks)
    print(
        bird,
        len(rows),
        np.mean(d["ref"] == y[:, None], axis=0).round(4),
        p.stat().st_size,
        flush=True,
    )


def load(k):
    with np.load(OUT / f"old{k}.npz", allow_pickle=False) as f:
        return {key: f[key] for key in f.files}


if __name__ == "__main__":
    for k in (2, 5):
        make(k, "cpu")
