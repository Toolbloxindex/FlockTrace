"""Fetch the five pinned V33DA++ overlap objects. Inventory without opening any labels or signals."""

from pathlib import Path
import argparse, json, hashlib, shutil, time
from collections import Counter
import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
SPEC = json.loads((ROOT / "sources.json").read_bytes())
SHARDS = [CACHE / Path(x["name"]).name for x in SPEC["files"]]
LIMIT = 1_200_000_000


def sha(f):
    with f.open("rb") as z:
        return hashlib.file_digest(z, "sha256").hexdigest()


def save(f, x):
    f.write_bytes(
        (json.dumps(x, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    )


def fetch(download):
    CACHE.mkdir(exist_ok=True)
    log = CACHE / "transport.jsonl"
    total = (
        sum(json.loads(s)["bytes"] for s in log.read_text().splitlines())
        if log.exists()
        else 0
    )
    for f, rec in zip(SHARDS, SPEC["files"]):
        size = rec["size"]
        if not f.exists() and download:
            if (
                total + size > LIMIT
                or shutil.disk_usage(CACHE).free < size + 5_000_000_000
            ):
                raise RuntimeError("Resource limit")
            p = f.with_suffix(".partial")
            u = f"{SPEC['source']}/resolve/{SPEC['revision']}/{rec['name']}"
            n = 0
            try:
                with requests.get(u, timeout=(10, 50), stream=True) as resp:
                    if resp.status_code != 200:
                        raise RuntimeError("HTTP " + str(resp.status_code))
                    with p.open("wb") as out:
                        for part in resp.iter_content(2**18):
                            n += len(part)
                            if n > size:
                                raise ValueError("Unexpected length")
                            out.write(part)
                if n != size or sha(p) != rec["sha256"]:
                    raise ValueError("Invalid download")
                p.replace(f)
            finally:
                total += n
                with log.open("a") as z:
                    z.write(
                        json.dumps(dict(name=f.name, bytes=n, utc=time.time())) + "\n"
                    )
        assert f.is_file() and f.stat().st_size == size and sha(f) == rec["sha256"], f
        print(f.name, size, "verified", flush=True)


def inventory():
    groups = Counter()
    ids = {}
    for f in SHARDS:
        p = pq.ParquetFile(f)
        print(f.name, p.metadata.num_rows, p.num_row_groups, p.schema_arrow.names[-10:])
        for batch in p.iter_batches(
            batch_size=64, columns=["experiment", "date", "video_stem"]
        ):
            for a in batch.to_pylist():
                k = (a["experiment"], str(a["date"]))
                assert ids.setdefault(a["video_stem"], k) == k
                groups[k] += 1
    print(sorted(groups.items()))
    print("Total", sum(groups.values()), "unique recordings", len(ids))
    assert sum(groups.values()) == 3784
    return sorted(d for e, d in groups if e == "juvExpBP01")


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--fetch", action="store_true")
    a = arg.parse_args()
    fetch(a.fetch)
    dates = inventory()
    print("Reserved pilot dates", dates[-3:])
