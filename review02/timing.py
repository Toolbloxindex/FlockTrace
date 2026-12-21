"""Check sample continuity and pose reuses without writing clips or paths."""

import sys
import numpy as np
from collections import defaultdict
from inputs import Path, records, batch, FS, save, sha


def aligned(r, s):
    if s["a"] < r["a"]:
        r, s = s, r
    x, y = r["audio"], s["audio"]
    lag = round((s["a"] - r["a"]) * FS)
    for err in (0, -1, 1, -2, 2, -3, 3, -4, 4):
        shift = lag + err
        l = max(0, -shift)
        h = min(y.shape[1], x.shape[1] - shift)
        if h > l and np.array_equal(x[:, l + shift : h + shift], y[:, l:h]):
            return abs(err)
    return 99


def run(root):
    seen = defaultdict(set)
    frames = defaultdict(set)
    out = {}
    # Compare complete 64-sample blocks every 64 pilot samples with every
    # transfer offset. An exact common segment of length >=127 is detectable.
    for part in ("bp01", "bp02", "bp05"):
        q, _, _ = records(root, part)
        poses = set()
        prior = 0
        matches = 0
        prior_keys = np.array(sorted(seen), dtype=np.uint64)
        for i, z in enumerate(batch(root, part, ["audio", "keypoints_3d"])):
            for a in z["keypoints_3d"]:
                h = sha(a.tobytes())
                prior += int(h in frames and part not in frames[h])
                frames[h].add(part)
                poses.add(h)
            x = z["audio"]
            q[i]["audio"] = x
            k = np.ascontiguousarray(x[:2].T).view(np.uint64).ravel()
            if len(prior_keys):
                idx = np.searchsorted(prior_keys, k).clip(max=len(prior_keys) - 1)
                for j in np.flatnonzero(k == prior_keys[idx]):
                    u = sha(x[:, j : j + 64].tobytes())
                    if u in seen[int(k[j])]:
                        matches += 1
        for r in q:
            x = r["audio"]
            k = np.ascontiguousarray(x[:2].T).view(np.uint64).ravel()
            for j in range(0, len(k) - 63, 64):
                seen[int(k[j])].add(sha(x[:, j : j + 64].tobytes()))
        groups = defaultdict(list)
        for r in q:
            groups[r["video_stem"]].append(r)
        lags = []
        missing = []
        events = 0
        for group in groups.values():
            for i, r in enumerate(group):
                for s in group[:i]:
                    common = min(r["b"], s["b"]) - max(r["a"], s["a"])
                    if common + 0.02 >= 0.001:
                        lags.append(aligned(r, s))
                    if common > 0 and r["slot"] != s["slot"]:
                        events += 1
                        for a, b in [(r, s), (s, r)]:
                            missing.append(
                                not any(
                                    name == b["bird_name"]
                                    and t == b["a"]
                                    and u == b["b"]
                                    for name, _, t, u in a["calls"]
                                )
                            )
        out[part] = dict(
            frames=len(poses),
            frames_in_prior_group=prior,
            matching_blocks_across_groups=matches,
            pairs_1ms=len(lags),
            aligned=int(sum(v != 99 for v in lags)),
            max_offset=max(lags, default=None),
            positive_pairs=events,
            missing_reciprocal_annotations=int(sum(missing)),
        )
        print(part, out[part], flush=True)
        del q
    save("timing", out)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
