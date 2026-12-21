"""Confirm public body-sensor availability, select controls, and cache without decoding."""

import argparse, time, shutil, re
import numpy as np
from catalog import (
    listing,
    HERE,
    CACHE,
    PROJECT,
    REV,
    BASE,
    META,
    sha,
    read,
    save,
    requests,
)
from pathlib import Path
import pyarrow.parquet as pq
from collections import Counter, defaultdict

CASES = HERE / "cases.json"
LABELS = PROJECT / "calibrate"
TARGET = "2021-08-09"
CAP = 98_000_000


def select():
    x = np.load(PROJECT / "bench" / "crosswalk.npz", allow_pickle=False)
    names = x["path"].astype(str)
    times = x["time"].astype(float)
    ref = np.load(PROJECT / "bench" / "waveforms.npz", allow_pickle=False)["n"]
    eligible = {}
    for k in (1, 2, 5):
        d = np.load(LABELS / f"forecasts/bp0{k}.output.npz", allow_pickle=False)
        y = np.load(LABELS / f"bp0{k}.reference.npy", allow_pickle=False)
        for j, i in enumerate(d["rows"]):
            eligible[names[i]] = (k, int(i), int(y[j]), int(d["calls"][j, 0]))
    assert len(eligible) == 13063
    available = {k: listing(k) for k in (1, 2, 5)}
    pool = defaultdict(list)
    for spec in META["files"]:
        p = PROJECT / "cache" / "ordinary" / spec["name"]
        assert sha(p.read_bytes()) == spec["sha256"]
        for item in pq.read_table(
            p,
            columns=["audio_path", "accelerometer_path", "date", "video_stem"],
            use_threads=False,
        ).to_pylist():
            name = item["audio_path"]
            if name not in eligible:
                continue
            k, i, y, pred = eligible[name]
            b = item["accelerometer_path"]
            assert b == name.replace("audio/", "accelerometer/")
            a = available[k].get(b)
            if a is None:
                continue
            date = item["date"]
            pool[date, y].append(
                dict(
                    k=k,
                    row=i,
                    n=int(ref[i, 0]),
                    date=date,
                    source=item["video_stem"],
                    label=y,
                    pred=pred,
                    body=b,
                    size=a[0],
                    digest=a[1],
                )
            )
    rows = []
    for (date, y), r in sorted(pool.items()):
        r = sorted(r, key=lambda x: sha(("V33DA body check|" + x["body"]).encode()))
        rows += r if date == TARGET else r[:12]
    assert (
        len({r["row"] for r in rows}) == len(rows)
        and sum(r["size"] for r in rows) < CAP
    )
    return rows


def data(d):
    assert re.fullmatch("[a-f0-9]{64}", d["digest"])
    return CACHE / "samples" / d["digest"]


def fetch():
    rows = read(CASES)
    assert rows == select()
    limit = CACHE / "requests.txt"
    used = (
        sum(int(line) for line in limit.read_text().splitlines())
        if limit.is_file()
        else 0
    )
    with requests.Session() as s:
        s.headers.update({"Accept-Encoding": "identity"})
        last = 0
        for i, d in enumerate(rows):
            assert re.fullmatch(
                r"accelerometer/juvExpBP0[125]/BP_[0-9_-]+\.wav", d["body"]
            )
            assert 500 < d["size"] < 600000
            dest = data(d)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                assert (
                    dest.stat().st_size == d["size"]
                    and sha(dest.read_bytes()) == d["digest"]
                )
                continue
            url = BASE + "/resolve/" + REV + "/" + d["body"]
            for attempt in range(4):
                time.sleep(max(0, last + 0.52 - time.monotonic()))
                last = time.monotonic()
                n = d["size"] + 1
                if used + n > CAP or shutil.disk_usage(CACHE).free < 5_000_000_000:
                    raise RuntimeError("resource")
                used += n
                with limit.open("a") as f:
                    f.write(str(n) + "\n")
                try:
                    with s.get(url, timeout=(8, 32), stream=True) as reply:
                        if reply.status_code == 429:
                            time.sleep(305)
                            continue
                        if reply.status_code in (408, 500, 502, 503, 504):
                            time.sleep(6)
                            continue
                        if reply.status_code != 200:
                            raise ValueError(("http", reply.status_code))
                        b = reply.raw.read(n)
                    if len(b) != n - 1 or sha(b) != d["digest"]:
                        raise ValueError("digest")
                    with dest.open("xb") as f:
                        f.write(b)
                    break
                except requests.RequestException:
                    time.sleep(5)
                except ValueError:
                    raise
                except Exception as e:
                    raise RuntimeError(type(e).__name__) from None
            else:
                raise RuntimeError(("retries exhausted", i))
            if i % 50 == 0:
                print("hashed", i + 1, used, flush=True)
    print("All verified", len(rows), used, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("action", choices=["select", "fetch"])
    mode = a.parse_args().action
    if mode == "select":
        rows = select()
        print(
            len(rows),
            sum(x["size"] for x in rows),
            Counter(x["date"] for x in rows),
            flush=True,
        )
        if not CASES.exists():
            save(CASES, rows)
        assert rows == read(CASES)
    else:
        fetch()
