"""Version check for the 100 GitHub examples. No microphone or image input."""

from collections import Counter
import argparse, sys
import pyarrow.parquet as pq
from prior import HERE, PROJECT, read, save, sha, paths

sys.path.insert(0, str(PROJECT / "sample"))
from verify import check, lookup, validated, COMMIT


def report():
    key = next(r for r in validated() if r["path"] == "v33da_sample.parquet")
    f = lookup(key)
    check(f.read_bytes(), key)
    ex = pq.read_table(f, use_threads=False)
    assert len(ex) == 100
    v = ex.column_names
    rows = {r["audio_path"]: r for r in ex.to_pylist()}
    assert set(rows) == {r["path"] for r in validated() if r["path"].endswith(".wav")}
    out = {}
    for old in [True, False]:
        n = 0
        z = Counter()
        hits = Counter()
        for p in paths(old):
            mine = pq.read_table(
                p,
                columns=v,
                use_threads=False,
                filters=[("audio_path", "in", list(rows))],
            )
            for r in mine.to_pylist():
                s = rows[r["audio_path"]]
                n += 1
                for c in v:
                    if r[c] != s[c]:
                        z[c] += 1
                if s["vocalizer_idx"] == r["vocalizer_idx"]:
                    hits[r["experiment"]] += 1
        assert n == 100
        out["before" if old else "current"] = dict(
            n=n, different=dict(z), same_slot=dict(hits)
        )
    return dict(sample=COMMIT, file=sha(f.read_bytes()), columns=v, revisions=out)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--record", action="store_true")
    args = a.parse_args()
    d = report()
    p = HERE / "sample.json"
    if args.record:
        save(p, d)
    assert d == read(p)
    print(d["revisions"], sha(p.read_bytes()))
