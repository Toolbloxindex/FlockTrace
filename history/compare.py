"""Descriptive comparison only. Never edit or overwrite the graded labels."""

from collections import Counter
import argparse, json
from prior import HERE, PROJECT, read, save, sha, paths, PRIOR, RELEASE
import pyarrow.parquet as pq
import pyarrow as pa
import numpy as np

RECORD = HERE / "comparison.json"
ARR = HERE / "labels.npz"


def compare():
    fields = Counter()
    changed = Counter()
    by_revision = [{}, {}]
    swaps = Counter()
    unchanged_names = Counter()
    for a, b in zip(paths(True), paths(False), strict=True):
        t = pq.read_table(a, use_threads=False)
        u = pq.read_table(b, use_threads=False)
        assert t.schema.names == u.schema.names
        ix = u["audio_path"].to_pylist()
        assert len(ix) == len(set(ix)) == len(t)
        if not t["audio_path"].equals(u["audio_path"]):
            order = {v: i for i, v in enumerate(t["audio_path"].to_pylist())}
            t = t.take(pa.array([order[v] for v in ix]))
        assert t["audio_path"].equals(u["audio_path"])
        for c in u.column_names:
            fields[c] += len(u)
            if not t[c].equals(u[c]):
                changed[c] += sum(
                    x != y
                    for x, y in zip(t[c].to_pylist(), u[c].to_pylist(), strict=True)
                )
        labels = ["experiment", "bird_name", "bird_color", "vocalizer_idx"]
        for values, db in zip((t, u), by_revision, strict=True):
            for name, r in zip(ix, values.select(labels).to_pylist(), strict=True):
                assert name not in db
                db[name] = tuple(r[k] for k in labels)
    x = np.load(PROJECT / "bench" / "crosswalk.npz", allow_pickle=False)
    names = x["path"].astype(str)
    assert len(set(names)) == len(names) == 33625
    assert all(set(db) == set(names) for db in by_revision)
    pairs = []
    for n in names:
        a, b = [d[n] for d in by_revision]
        assert a[0] == b[0]
        if a != b:
            swaps["/".join(map(str, a)) + " -> " + "/".join(map(str, b))] += 1
        else:
            unchanged_names["/".join(map(str, b))] += 1
        pairs.append([a[-1], b[-1]])
    y = np.asarray(pairs, dtype=np.int8)
    body = read(PROJECT / "motion" / "measurements.json")
    outcomes = {}
    for k in (1, 2, 5):
        cases = [r for r in body if r["k"] == k]
        assert all(y[r["row"], 1] == r["label"] for r in cases)
        counts = [int(sum(r["body"] == y[r["row"], j] for r in cases)) for j in (0, 1)]
        out = np.load(
            PROJECT / "calibrate" / f"forecasts/bp0{k}.output.npz", allow_pickle=False
        )
        ref = np.load(
            PROJECT / "calibrate" / f"bp0{k}.reference.npy", allow_pickle=False
        )
        assert np.array_equal(ref, y[out["rows"], 1])
        outcomes[str(k)] = dict(
            body_n=len(cases),
            body=counts,
            n=len(ref),
            sealed=(out["calls"][:, 0, None] == y[out["rows"]]).sum(0).tolist(),
            changed=int((y[out["rows"], 0] != y[out["rows"], 1]).sum()),
        )
    result = dict(
        before=PRIOR,
        current=RELEASE,
        fields=dict(fields),
        changes=dict(changed),
        swaps=dict(swaps),
        unchanged=dict(unchanged_names),
        outcomes=outcomes,
        sha256=sha(y.tobytes()),
        rows=len(y),
        different=int(np.sum(y[:, 0] != y[:, 1])),
    )
    return y, result


def run(record):
    y, v = compare()
    if record:
        with ARR.open("xb") as f:
            np.savez_compressed(f, before=y[:, 0], current=y[:, 1])
        save(RECORD, v)
    assert read(RECORD) == v
    a = np.load(ARR, allow_pickle=False)
    assert np.array_equal(y, np.column_stack([a["before"], a["current"]]))
    print(
        json.dumps(
            {k: v[k] for k in v if k not in ["fields", "unchanged"]}, sort_keys=True
        )
    )
    print(v["unchanged"])


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--record", action="store_true")
    run(a.parse_args().record)
