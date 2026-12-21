"""Fetch only required public shards, verify them, and index five-microphone windows."""

import json, shutil, time, requests
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from field import read, ROOT
from source import CACHE, sha, fetch
from split import decode
from paired import snippets, clock

DIR = CACHE / "long"


def traffic():
    result = 0
    for f in [CACHE / "transport.jsonl", DIR / "transfer.jsonl"]:
        if f.exists():
            result += sum(json.loads(l)["bytes"] for l in f.read_text().splitlines())
    return result


def download(spec, header, online, progress):
    p = DIR / Path(header["name"]).name
    size = header["size"]
    if not p.exists() and online:
        u = spec["source"] + "/resolve/" + spec["revision"] + "/" + header["name"]
        if header["name"].split("/")[0] != "overlap_padded" or not u.startswith(
            "https://huggingface.co/datasets/songbirdini/v33da_pp/resolve/"
        ):
            raise ValueError("unexpected source")
        for attempt in range(2):
            used = traffic()
            if (
                used + size > 13_600_000_000
                or shutil.disk_usage(DIR).free < size + 7_500_000_000
            ):
                raise RuntimeError("resource stop")
            n = 0
            temp = p.with_suffix(".partial")
            try:
                with requests.get(
                    u,
                    headers={"Accept-Encoding": "identity"},
                    stream=True,
                    timeout=(12, 105),
                ) as r:
                    if r.status_code != 200:
                        raise ValueError("HTTP " + str(r.status_code))
                    with temp.open("wb") as f:
                        for b in r.iter_content(2**20):
                            n += len(b)
                            if n > size:
                                raise ValueError("length")
                            f.write(b)
                            if n % (256 * 2**20) == 0:
                                progress(10, round((used + n) / 1e6))
                if n != size or sha(temp) != header["sha256"]:
                    raise IOError("incomplete or invalid bytes")
                temp.replace(p)
                break
            except (requests.RequestException, IOError):
                if attempt:
                    raise RuntimeError("acquisition failed") from None
                time.sleep(3)
            finally:
                with (DIR / "transfer.jsonl").open("a") as f:
                    f.write(
                        json.dumps(dict(bytes=n, part=p.name, utc=time.time())) + "\n"
                    )
    assert p.is_file() and p.stat().st_size == size and sha(p) == header["sha256"]
    return p


def extract(tags, online, progress):
    spec = read(ROOT / "anchors.json")
    DIR.mkdir(exist_ok=True, parents=True)
    fetch(online)
    table = {j: (tag, path) for tag in tags for j, path, *_ in spec["cases"][tag]}
    assert len(table) == sum(len(spec["cases"][tag]) for tag in tags)
    idx = {}
    start = 0
    for i, rec in enumerate(spec["shards"]):
        end = start + rec["n"]
        if any(start <= j < end for j in table):
            progress(11, i)
            p = download(spec, rec, online, progress)
            scan = pq.ParquetFile(p, memory_map=True, pre_buffer=False)
            k = start
            for batch in scan.iter_batches(
                batch_size=12, columns=["audio", "audio_path"], use_threads=False
            ):
                for row in range(batch.num_rows):
                    if k in table:
                        part, name = table[k]
                        assert batch.column("audio_path")[row].as_py() == name
                        raw = batch.column("audio")[row].as_py()
                        assert len(raw) < 2_700_000
                        data = decode(raw)
                        assert (
                            data.dtype == np.float32
                            and data.shape[0] == 5
                            and np.isfinite(data).all()
                        )
                        if shutil.disk_usage(DIR).free < 5_100_000_000:
                            raise RuntimeError("resource stop")
                        target = DIR / f"window-{k:04d}.npy"
                        target.write_bytes(raw)
                        idx[k] = dict(sha256=sha(target), n=int(data.shape[1]))
                    k += 1
                if k % 120 < 12:
                    progress(12, k)
            assert k == end
            scan.close()
            del scan
        start = end
    assert set(idx) == set(table)
    return idx


def windows(tag, checks):
    cases = read(ROOT / "anchors.json")["cases"][tag]
    for j, *_ in cases:
        target = DIR / f"window-{j:04d}.npy"
        assert sha(target) == checks[j]["sha256"]
        x = np.load(target, allow_pickle=False)
        yield j, x


def alignment(tag, checks):
    lookup = snippets(tag, read(ROOT / "anchors.json")["cases"][tag])
    return {i: clock(x, *lookup[i]) for i, x in windows(tag, checks)}
