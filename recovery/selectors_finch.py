"""Construct recovery tests on recorded filenames and times. No caller or pose input."""

import collections, hashlib, sys, json, argparse
from listing import read, PROJECT, CACHE, BIRDS, S, HERE, index, dataset
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from crop import HZ

sys.path.insert(0, str(S))
from timeline import times, get


def sha(x):
    return hashlib.sha256(x).hexdigest()


def save(p, data):
    p.write_bytes((json.dumps(data, sort_keys=True, indent=2) + "\n").encode())


def list_rows(refresh=False):
    a = CACHE / "layout"
    if refresh:
        names = []
        moments = []
        for i in range(23):
            names.extend(r["audio_path"][:-10] + ".wav" for r in get(i, ["audio_path"]))
            moments.extend(times(i))
    else:
        names = read(a / "names.json")[:33625]
        moments = read(a / "times.json")[:33625]
    assert len(names) == len(moments) == len(set(names)) == 33625
    return list(zip(names, moments, strict=True))


def previous():
    seen = {
        key for r in read(PROJECT / "single/files.json").values() for key in r["files"]
    }
    seen.update(
        x[2]
        for d in read(PROJECT / "crosscheck/files.json").values()
        for e in d["windows"]
        for x in e["short"]
    )
    spans = collections.defaultdict(list)
    for values in read(S / "anchors.json")["cases"].values():
        for _, name, s, e in values:
            src = Path(name).stem.rsplit("_", 2)[0]
            spans[src].append((s - 2.010, e + 2.010))
    assert len(seen) == 5960 and len(spans) == 261
    return seen, spans


def prepare(refresh=False):
    t = list_rows(refresh)
    seen, spans = previous()
    info = dataset(False)
    ordinary = {}
    for spec in info["files"]:
        p = CACHE / "ordinary" / spec["name"]
        assert sha(p.read_bytes()) == spec["sha256"]
        for r in pq.read_table(
            p, columns=["audio_path", "audio", "video_stem"]
        ).to_pylist():
            assert r["audio"] is None and r["audio_path"] not in ordinary
            ordinary[r["audio_path"]] = r["video_stem"]
    assert len(ordinary) == len(t)
    progress = {}
    pilot = []
    confirm = []
    for bird in BIRDS:
        s = index(bird, False)
        w = index(bird, True) if bird != BIRDS[0] else {}
        count = 0
        paired = 0
        nearly = 0
        challenge = []
        pool = []
        missing = []
        for i, (p, r) in enumerate(t):
            if r["experiment"] != bird:
                continue
            stem = r["video_stem"]
            assert ordinary[p] == stem
            count += 1
            if p not in s:
                missing.append(p)
                continue
            a, b = r["event_onset_sec"], r["event_offset_sec"]
            expected = int((round(b, 3) + 0.010) * HZ) - int((round(a, 3) - 0.010) * HZ)
            if 112 + expected * 20 == s[p][0]:
                nearly += 1
            if p in seen or any(b >= j and a <= k for j, k in spans[stem]):
                continue
            q = "padded/" + p[:-4] + "_p2000.wav"
            data = dict(
                row=i, source=stem, group=bird, path=p, onset=a, offset=b, short=s[p]
            )
            pool.append(data)
            if q in w:
                paired += 1
                challenge.append(dict(data, mirror=[q, *w[q]]))
        assert count == len(s) + len(missing)
        # One per source, with recording choice and event choice fixed by filename hashes.
        chosen = set()
        challenge.sort(key=lambda r: sha(("latest-pair-test/" + r["path"]).encode()))
        n = 0 if bird == BIRDS[0] else 12
        if n:
            for d in challenge:
                if d["source"] in chosen:
                    continue
                pilot.append(d)
                chosen.add(d["source"])
                if len(chosen) == n:
                    break
            assert len(chosen) == n
        pool.sort(key=lambda r: sha(("new-recordings/" + r["path"]).encode()))
        other = set()
        for d in pool:
            if d["source"] in chosen | other:
                continue
            confirm.append(d)
            other.add(d["source"])
        progress[bird] = dict(
            expected=count,
            listed=len(s),
            length_match=nearly,
            eligible=len(pool),
            with_mirror=paired,
            pilot=len(chosen),
            replication=len(other),
            missing=len(missing),
            absent_names_hash=sha(("\n".join(sorted(missing)) + "\n").encode()),
        )
    assert not {r["source"] for r in pilot} & {r["source"] for r in confirm}
    print(json.dumps(progress))
    return {"pilot": pilot, "confirmation": confirm, "coverage": progress}


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--record", action="store_true")
    a.add_argument("--refresh", action="store_true")
    args = a.parse_args()
    res = prepare(args.refresh)
    path = HERE / "selection.json"
    if args.record:
        assert not path.exists()
        save(path, res)
    assert res == read(path)
    print(sha(path.read_bytes()))
