"""Additional integrity checks. Run only after recording the frozen decision."""

import argparse, io, warnings
import numpy as np
from scipy.io import wavfile
from indexed import PATHS, HASHES, checked, arrays, digests, waveforms
from recover import DEFAULT, guard, score, shards, catalogue, FILE, save
from capture import HERE, ROOT, sha, read
from crop import samples, span, HZ
from pairs import selected, ARCHIVE


def earlier():
    for group in read(ROOT / "single/files.json").values():
        for path, (n, h) in group["files"].items():
            yield "isolated", path, n, h, ROOT / "cache" / "ordinary" / "waves" / h
    for group in read(ROOT / "crosscheck/files.json").values():
        for window in group["windows"]:
            for _, __, path, n, h in window["short"]:
                yield "stream", path, n, h, ROOT / "cache" / "crosscheck" / h
    for d in selected("pilot") + selected("confirmation"):
        n, h = d["short"]
        yield "paired", d["path"], n, h, ARCHIVE / h


def compare(name, n, h, p):
    b = p.read_bytes()
    assert len(b) == n and sha(b) == h
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", wavfile.WavFileWarning)
        rate, t = wavfile.read(io.BytesIO(b))
    assert rate == 24414 and t.dtype == np.dtype("f4") and t.shape[1] == 5
    return samples(t.T.copy())


def main(record, folder):
    guard()
    assert score(folder, read(FILE), True) == read(HERE / "result.json")
    index = arrays(PATHS)
    names = checked(index)
    where = {k: i for i, k in enumerate(names)}
    rows = catalogue(folder)
    v = digests(rows)
    if record:
        with HASHES.open("xb") as f:
            np.savez_compressed(f, **v)
    w = waveforms()
    assert all(np.array_equal(w[k], x) for k, x in v.items())
    pairs = {}
    seen = set()
    for key, name, n, h, p in earlier():
        assert name not in seen
        seen.add(name)
        j = where[name]
        ref = compare(name, n, h, p)
        assert index["size"][j] == n
        hit = [r == ref for r in rows[j][:3]]
        if key not in pairs:
            pairs[key] = np.zeros(4, dtype=np.int64)
        pairs[key] += np.asarray([1, *hit])
    assert len(seen) == 6587
    rms = np.concatenate([d["rms"] for d in shards(folder)])
    groups = {}
    clips = []
    edge = []
    for j, name in enumerate(names):
        cohort = name.split("/")[1]
        a, b = index["time"][j].astype(float)
        i, k = span(a, b, rows[j][4])
        assert k - i == rows[j][3]
        n = int(index["size"][j])
        g = groups.setdefault(
            cohort,
            dict(
                n=0,
                listed=0,
                same_size=0,
                absent=0,
                absent_all_active=0,
                absent_any_active=0,
                samples=0,
            ),
        )
        g["n"] += 1
        g["samples"] += rows[j][3]
        if n > 0:
            g["listed"] += 1
            g["same_size"] += int(n == 112 + 20 * rows[j][3])
            if n != 112 + 20 * rows[j][3]:
                clips.append([j, n, rows[j][3]])
        else:
            g["absent"] += 1
            g["absent_all_active"] += int(np.min(rms[j]) > 1.0e-10)
            g["absent_any_active"] += int(np.max(rms[j]) > 1.0e-10)
        right = int((round(b, 3) + 0.010) * HZ) - int(max(0.0, round(a, 3) - 2) * HZ)
        if right > rows[j][4]:
            edge.append([j, right - rows[j][4], n > 0])
    d = dict(
        previous={k: q.tolist() for k, q in pairs.items()},
        groups=groups,
        length_exceptions=clips,
        clipped_at_end=edge,
        coincident_ordinals=int(np.sum(index["legacy"] == np.arange(33625))),
        unique_audio=len({r[0] for r in rows}),
        table=sha(HASHES.read_bytes()),
        mapping=sha(PATHS.read_bytes()),
    )
    path = HERE / "additional.json"
    if record:
        save(path, d)
    assert d == read(path)
    print(d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    p.add_argument("--folder", type=type(DEFAULT), default=DEFAULT)
    a = p.parse_args()
    main(a.record, a.folder)
