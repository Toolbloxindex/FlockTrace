"""Camera-coordinate study. No caller targets, network calls or on-body input."""

from align import fixture, day, ranks, CORNERS, VIEWS
from choose import MAN, DATES
from frames import HERE, PROJECT, poses, read, sha, save
import argparse
import numpy as np

LOCK = HERE / "manifest.json"
RULE = HERE / "pilot.lock.json"
CONFIRM = HERE / "transfer.lock.json"


def manifest():
    return {
        f: sha((HERE / f).read_bytes())
        for f in [
            "frames.py",
            "choose.py",
            "videos.json",
            "align.py",
            "analyze.py",
            "PROTOCOL.md",
        ]
    } | {"stream/main.json": sha((PROJECT / "stream/main.json").read_bytes())}


def guard(k):
    assert manifest() == read(LOCK)
    assert (
        sha(LOCK.read_bytes())
        in read(RULE if k == 1 else CONFIRM)["snapshot"]["command"]
    )
    assert len({x["sha"] for x in read(MAN)}) == 108


def audit(q, k):
    n = 12
    tables = {v: [] for v in VIEWS}
    fallback = {v: [] for v in VIEWS}
    registration = {v: [] for v in VIEWS}
    summaries = {}
    for t in DATES[k]:
        assert len(q[t]["source"]) == n
        views = {}
        for view in VIEWS:
            item = q[t]["views"][view]
            tr = item["translation"]
            x, y, *_ = CORNERS[view]
            error = float(np.hypot(tr["x"] - x, tr["y"] - y))
            registration[view].append(error)
            # Rows of a matrix are **fixed** tracks and boxes. Columns index images that day.
            matrix = []
            full = []
            for birds in item["rows"]:
                roi = []
                misses = []
                for name in ["subtract", "local"]:
                    roi.append(
                        np.mean(
                            [ranks(np.array(b[name]["scores"])) for b in birds], axis=0
                        )
                    )
                    misses.append(sum(b[name]["case"] == "whole" for b in birds))
                matrix.append(roi)
                full.append(misses)
            d = np.array(matrix)
            h = np.array(full)
            assert d.shape == (12, 2, 12)
            assert np.allclose(d.mean(2), 0.5)
            tables[view].append(d)
            fallback[view].append(h)
            a, b = d[np.arange(n), :, np.arange(n)].mean(0)
            views[view] = dict(
                subtract=float(a),
                local=float(b),
                gain=float(b - a),
                error_px=error,
                estimate=tr,
                full_image=h.sum(0).tolist(),
                tracks=sum(map(len, item["rows"])),
            )
        summaries[t] = views
    # Conditional randomization over the 12 clips on each day. The two views stay paired.
    seed = 297135 + k
    rng = np.random.default_rng(seed)
    perm = np.argsort(rng.random((19999, 3, n)), axis=2)
    perms = {}
    output = {}
    checks = {}
    for v in VIEWS:
        d = np.stack(tables[v])
        h = np.stack(fallback[v])
        actual = d[:, np.arange(n), :, np.arange(n)].transpose(1, 0, 2)
        assert actual.shape == (3, n, 2)
        a, b = actual.mean((0, 1))
        difference = d[:, :, 1, :] - d[:, :, 0, :]
        permuted = difference[
            np.arange(3)[None, :, None], np.arange(n)[None, None, :], perm
        ].mean((1, 2))
        perms[v] = permuted
        p = float((1 + np.sum(permuted >= b - a - 1.0e-12)) / 20000)
        output[v] = dict(
            subtract=float(a),
            local=float(b),
            gain=float(b - a),
            randomization=p,
            null_mean=float(permuted.mean()),
            median_error=float(np.median(registration[v])),
            full_image=h.sum((0, 1)).tolist(),
            days=int(((actual[:, :, 1] - actual[:, :, 0]).mean(1) > 0).sum()),
        )
        checks[v] = dict(
            absolute=bool(b >= 0.8),
            gain=bool(b - a >= 0.18),
            all_days=output[v]["days"] == 3,
            alignment=output[v]["median_error"] <= 32.0,
            permutation=p <= 0.01,
        )
    return dict(
        by_date=summaries,
        summary=output,
        checks=checks,
        verdict="PASS" if all(all(x.values()) for x in checks.values()) else "STOP",
    )


def run(k, stage):
    guard(k)
    evidence = HERE / f"bp0{k}.measurements.json"
    result = HERE / f"bp0{k}.result.json"
    if stage != "score":
        records = [d for d in read(MAN) if d["k"] == k]
        assert len(records) == 36
        tracks = poses([d["video_path"] for d in records])
        fresh = {}
        for t in DATES[k]:
            fresh[t] = day([d for d in records if d["date"] == t], tracks)
            print(k, t, "decoded", flush=True)
        if stage == "record":
            save(evidence, fresh)
        assert fresh == read(evidence)
    data = read(evidence)
    out = audit(data, k)
    if stage == "record":
        save(result, out)
    assert out == read(result)
    print(
        k,
        out["verdict"],
        out["summary"],
        out["checks"],
        sha(result.read_bytes()),
        flush=True,
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage", choices=["freeze", "record", "check", "score"])
    a.add_argument("group", choices=["pilot", "confirm"], nargs="?", default="pilot")
    args = a.parse_args()
    fixture()
    if args.stage == "freeze":
        save(LOCK, manifest())
        print(sha(LOCK.read_bytes()))
    else:
        for i in [1] if args.group == "pilot" else [2, 5]:
            run(i, args.stage)
