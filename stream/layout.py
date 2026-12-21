"""Inspect column layout before deciding whether a scene-level validation is feasible."""

from pathlib import Path
import struct
import json
import requests
import pyarrow.parquet as pq
import pyarrow as pa
import hashlib, sys

ROOT = Path(__file__).resolve().parent
FILES = json.loads((ROOT / "files.json").read_bytes())
C = ROOT.parent / "cache" / "layout"


def block(item, start, stop):
    n = stop - start
    assert 0 <= start < stop <= item["size"] and n <= 1_048_576
    url = FILES["source"] + "/resolve/" + FILES["revision"] + "/" + item["name"]
    k = f"bytes={start}-{stop - 1}"
    C.mkdir(exist_ok=True, parents=True)
    p = C / (Path(item["name"]).name + f".{start}.{stop}")
    if p.exists():
        data = p.read_bytes()
    else:
        with requests.get(
            url,
            headers={"Range": k, "Accept-Encoding": "identity"},
            stream=True,
            timeout=(8, 28),
        ) as r:
            expected = f"bytes {start}-{stop - 1}/{item['size']}"
            if r.status_code != 206 or r.headers.get("Content-Range") != expected:
                raise ValueError(f"Unsupported byte range {r.status_code}")
            data = r.raw.read(n + 1)
            if len(data) != n:
                raise ValueError("Length")
            p.write_bytes(data)
            with (C / "requests.jsonl").open("a") as f:
                f.write(
                    json.dumps(
                        [item["name"], start, stop, hashlib.sha256(data).hexdigest()]
                    )
                    + "\n"
                )
    assert len(data) == n
    return data


def footer(item):
    size = item["size"]
    tail = block(item, size - 65536, size)
    assert tail[-4:] == b"PAR1"
    n = struct.unpack("<I", tail[-8:-4])[0] + 8
    if n > len(tail):
        tail = block(item, size - n, size - 65536) + tail
    return tail[-n:]


def layout(item):
    meta = footer(item)
    data = pq.read_metadata(pa.BufferReader(b"PAR1" + meta))
    return data


if __name__ == "__main__":
    for i in map(int, sys.argv[1:]):
        item = FILES["files"][i]
        d = layout(item)
        print(i, item["name"], d.num_rows, d.num_row_groups)
        g = d.row_group(0)
        for k in range(g.num_columns):
            c = g.column(k)
            if c.path_in_schema in [
                "experiment",
                "audio",
                "audio_path",
                "keypoints_3d",
                "video_stem",
                "accelerometer",
                "event_onset_sec",
                "vocalizer_idx",
                "date",
            ]:
                print(
                    c.path_in_schema,
                    c.compression,
                    c.data_page_offset,
                    c.dictionary_page_offset,
                    c.total_compressed_size,
                    c.num_values,
                    c.has_offset_index,
                )
