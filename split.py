"""Source partition and typed input boundary. No radio, accelerometer or identifiers go into the scorer."""

from dataclasses import dataclass
import io
import numpy as np
from source import SHARDS, pq

# Microphone positions in mm and sampling convention from
# https://github.com/marisbasha/v33da/blob/119b59088cba9b4b873a081152d7bb8bacb21f65/v33da/data/dataset.py
RATE = 24414.0625
MICS = np.array(
    [
        [682, -1060, 775],
        [303, -1266, 775],
        [682, -1434, 775],
        [1020, -1266, 775],
        [855, -1266, 1265],
    ],
    float,
)
PART = {
    "train": (
        "juvExpBP01",
        [
            "2021-07-31",
            "2021-08-01",
            "2021-08-02",
            "2021-08-03",
            "2021-08-04",
            "2021-08-05",
        ],
        1584,
    ),
    "tune": ("juvExpBP01", ["2021-08-06"], 170),
    "pilot": ("juvExpBP01", ["2021-08-07", "2021-08-08", "2021-08-09"], 330),
    "bp02": ("juvExpBP02", ["2022-05-24", "2022-05-25", "2022-05-26"], 1667),
    "bp05": ("juvExpBP05", ["2023-07-10", "2023-07-11", "2023-07-12"], 33),
}


def select(split, columns):
    experiment, days, n = PART[split]
    seen = 0
    for f in SHARDS:
        q = pq.read_table(
            f,
            use_threads=False,
            columns=columns,
            filters=[("experiment", "=", experiment), ("date", "in", days)],
        )
        for row in q.to_pylist():
            seen += 1
            yield row
    assert seen == n, (split, seen, n)


def decode(buf):
    x = np.load(io.BytesIO(buf), allow_pickle=False)
    assert np.issubdtype(x.dtype, np.number)
    return x


@dataclass(frozen=True)
class Sample:
    audio: np.ndarray
    poses: np.ndarray


def inputs(split):
    for r in select(split, ["audio", "keypoints_3d"]):
        a = decode(r["audio"])
        p = decode(r["keypoints_3d"])
        assert a.ndim == 2 and a.shape[0] == 5 and np.isfinite(a).all()
        assert p.ndim == 4 and p.shape[1:] == (
            (4 if split in ["train", "tune", "pilot"] else 3),
            5,
            3,
        )
        yield Sample(a, p)


def labels(split):
    return np.array([int(r["vocalizer_idx"]) for r in select(split, ["vocalizer_idx"])])


def groups(split):
    return [tuple(x.values()) for x in select(split, ["date", "video_stem"])]
