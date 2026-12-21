"""Known single-call evidence in each training context. Labels only in BP01 train and tune."""

from events import read_index, paths, bounds, save, ROOT, sha
from collections import defaultdict
import numpy as np
import pyarrow.parquet as pq
from ordinary import MANIFEST as INDEX, DATA
from split import decode


def expand(part, anchors, v):
    assert part in ["train", "tune"]
    by = defaultdict(list)
    for r in v[:33625]:
        by[r["video_stem"]].append(r)
    table = {}
    need = {}
    for j, key, start, end in anchors["cases"][part]:
        anchor = v[33625 + j]
        assert anchor["audio_path"] == key
        records = []
        for r in by[anchor["video_stem"]]:
            a, b = bounds(r)
            if a < start - 1.94 or b > end + 1.94:
                continue
            assert r["date"] == anchor["date"]
            records.append((r["original"], a - start, b - start))
            need[r["original"]] = r["video_stem"]
        table[str(j)] = records
    xyz = {}
    for z in INDEX["files"]:
        f = DATA / z["name"]
        assert sha(f) == z["sha256"]
        q = pq.read_table(
            f,
            columns=["audio_path", "video_stem", "vocalizer_idx", "keypoints_3d"],
            filters=[("audio_path", "in", list(need))],
            use_threads=False,
        )
        for r in q.to_pylist():
            path = r["audio_path"]
            assert path in need and r["video_stem"] == need[path] and path not in xyz
            poses = decode(r["keypoints_3d"])
            assert poses.shape[1:] == (4, 5, 3)
            x = np.median(poses[:, int(r["vocalizer_idx"]), 0].astype(float), 0)
            assert np.isfinite(x).all()
            xyz[path] = np.round(x, 3).tolist()
    assert len(xyz) == len(need)
    print(part, len(need), sum(len(k) for k in table.values()), len(table), flush=True)
    return {
        i: [[round(a, 6), round(b, 6), *xyz[k]] for k, a, b in arr]
        for i, arr in table.items()
    }


def main():
    v = read_index()
    a, m = paths()
    d = {part: expand(part, a, v) for part in ["train", "tune"]}
    p = ROOT / "nearby.json"
    if not p.exists():
        save(p, d)
    assert __import__("json").loads(p.read_bytes()) == d
    print(p.stat().st_size, sha(p))


if __name__ == "__main__":
    main()
