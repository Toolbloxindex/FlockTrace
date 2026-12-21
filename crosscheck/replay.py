"""Cross-reference published WAV clocks and compare CPU with frozen T4 proposals."""

import argparse, sys, json
from inputs import HERE, CASES, S, load, raw, sha, BIRDS

sys.path.insert(0, str(S))
import field
import numpy as np


def samples(window, fragment):
    # Require unique and bitwise-identical multichannel containment, independent of expected time.
    whole = window[0].tobytes()
    part = fragment[0].tobytes()
    i = whole.find(part)
    assert i >= 0 and i % 4 == 0 and whole.find(part, i + 1) == -1
    k = i // 4
    assert np.array_equal(window[:, k : k + fragment.shape[1]], fragment)
    return k, k + fragment.shape[1]


def collect(k):
    root = S / k
    note = load(root / "training.json")
    assert note["sha256"] == sha((S / "pilot/final.npz").read_bytes())
    all_rows = {}
    for fn, digest in sorted(note["packets"].items()):
        path = root / fn
        assert sha(path.read_bytes()) == digest
        with np.load(path, allow_pickle=False) as f:
            d = {key: f[key] for key in f.files}
        for i, j in enumerate(d["ids"]):
            assert int(j) not in all_rows
            all_rows[int(j)] = {name: v[i] for name, v in d.items()}
    return all_rows


def replay(tag, net, space):
    rate = 24414.0625
    info = load(CASES)[tag]
    rows = collect(tag)
    points = []
    missing = 0
    bad = []
    n = 0
    exact = 0
    same_frame = 0
    delta = 0
    diff = {}
    twelve = 0
    for d in info["windows"]:
        j = d["j"]
        x = raw(d["long"])
        original = rows[j]
        assert x.shape == (5, original["lengths"])
        missing += d["missing"]
        for a, b, *p in d["short"]:
            y = raw(p)
            t, u = samples(x, y)
            origin = original["origin"]
            err1 = (a - d["onset"] + origin - 0.01) * rate - t
            err2 = (b - d["onset"] + origin + 0.01) * rate - u
            points.append([j, p[2], round(float(err1), 6), round(float(err2), 6)])
        by, _ = field.infer(space, net, space.observe(x))
        by["reverse"] = field.infer(space, net, space.observe(x[::-1].copy()))[0][
            "learn_field"
        ]
        assert set(by) == set(original) - {"lengths", "origin", "ids"}
        for key, z in by.items():
            w = original[key]
            different = np.any(w != z, axis=1)
            tdiff = w[:, 0] != z[:, 0]
            errors = np.abs(w[:, 1:].astype(int) - z[:, 1:].astype(int)).max(axis=1)
            v = diff.setdefault(key, [0, 0, 0, 0])
            v[0] += len(w)
            v[1] += int(different.sum())
            v[2] += int(tdiff.sum())
            v[3] = max(v[3], int(errors[~tdiff].max(initial=0)))
            if key == "learn_field":
                twelve += int(not different.any())
                n += len(w)
                exact += int((~different).sum())
                same_frame += int((~tdiff).sum())
                delta = max(delta, v[3])
                for i in np.flatnonzero(different):
                    bad.append([j, int(i), w[i].tolist(), z[i].tolist()])
    q = np.array([p[2:] for p in points])
    out = dict(
        tag=tag,
        mirrored=len(info["windows"]),
        absent=len(info["unavailable"]),
        aligned=len(points),
        short_absent=missing,
        max_abs_start_samples=float(abs(q[:, 0]).max()),
        max_abs_end_samples=float(abs(q[:, 1]).max()),
        max_abs_ms=round(float(abs(q).max()) * 1000 / rate, 7),
        proposals=n,
        identical=exact,
        all_twelve=twelve,
        same_time=same_frame,
        max_same_time_mm_per_axis=delta,
    )
    print(out, flush=True)
    return dict(out, clock=points, differences=bad, methods=diff)


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("part", choices=sorted(BIRDS))
    arg.add_argument("--record", action="store_true")
    a = arg.parse_args()
    assert (
        sha(CASES.read_bytes())
        == "6f8c1a2ece2462227ac830124af1d676620552aeecc84ac7c6188a8f446439dd"
    )
    field.meter.prepare(879313)
    net = field.restore(S / "pilot/final.npz", "cpu")
    output = replay(a.part, net, field.Space(field.loadcal(), "cpu"))
    path = HERE / (a.part + ".json")
    if a.record:
        with path.open("x", encoding="utf8", newline="\n") as f:
            json.dump(output, f, sort_keys=True, indent=2)
            f.write("\n")
    assert load(path) == output
    print(sha(path.read_bytes()))


if __name__ == "__main__":
    main()
