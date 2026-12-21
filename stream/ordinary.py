"""Fetch the V33DA index. Summarize coverage without inspecting target labels or waveforms."""

import collections, json, hashlib, shutil, time
from pathlib import Path
import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "cache" / "ordinary"
MANIFEST = json.loads((ROOT / "main.json").read_bytes())


def sha(f):
    with f.open("rb") as g:
        return hashlib.file_digest(g, "sha256").hexdigest()


def get(meta):
    DATA.mkdir(exist_ok=True, parents=True)
    p = DATA / meta["name"]
    if not p.exists():
        assert shutil.disk_usage(DATA).free > 5_300_000_000
        u = MANIFEST["source"] + "/resolve/" + MANIFEST["revision"] + "/" + meta["name"]
        with requests.get(u, stream=True, timeout=(8, 45)) as r:
            if r.status_code != 200:
                raise ValueError(r.status_code)
            b = r.raw.read(meta["size"] + 1)
            if (
                len(b) != meta["size"]
                or hashlib.sha256(b).hexdigest() != meta["sha256"]
            ):
                raise ValueError("bad file")
            p.write_bytes(b)
        time.sleep(0.2)
    assert sha(p) == meta["sha256"]
    return p


def inventory():
    group = collections.Counter()
    audio = collections.Counter()
    files = collections.defaultdict(set)
    ids = collections.defaultdict(set)
    for x in MANIFEST["files"]:
        p = get(x)
        tab = pq.read_table(
            p, columns=["date", "experiment", "video_stem", "audio_path"]
        )
        for row in tab.to_pylist():
            k = row["experiment"]
            group[k] += 1
            files[k].add(row["video_stem"])
            ids[k].add(row["audio_path"])
        d = pq.read_metadata(p)
        for i in range(d.num_row_groups):
            g = d.row_group(i)
            for j in range(g.num_columns):
                c = g.column(j)
                if c.path_in_schema == "audio":
                    audio["compressed_bytes"] += c.total_compressed_size
        print(
            p.name,
            tab.num_rows,
            sorted(set(tab.column("experiment").to_pylist())),
            flush=True,
        )
    for k in sorted(group):
        print(k, group[k], len(files[k]), len(ids[k]))
    print(audio)


if __name__ == "__main__":
    inventory()
