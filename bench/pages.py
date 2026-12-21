"""Identify the two zstd frames used for audio values in this pinned version only.

This is an inventory generator for the release, never a general Parquet decoder.
It verifies the definition levels and all dictionary codes against ordinal order.
"""

import argparse, json, sys, time
import zstandard as zstd
from indexed import PROJECT, HERE, read, sha

sys.path.insert(0, str(PROJECT / "stream"))
from layout import FILES, layout, block, footer


def varint(b, i):
    v = 0
    for bit in range(0, 35, 7):
        x = b[i]
        i += 1
        v |= (x & 127) << bit
        if x < 128:
            return v, i
    raise ValueError("varint")


def definitions(b, m):
    n = int.from_bytes(b[:4], "little")
    a, i = varint(b, 4)
    if a != 2 * m or i + 1 != 4 + n or b[i] != 1:
        raise ValueError("Unexpected definitions")
    return i + 1


def order(blob, n):
    i = definitions(blob, n)
    width = blob[i]
    i += 1
    assert width == (n - 1).bit_length()
    codes = []
    while i < len(blob):
        a, i = varint(blob, i)
        assert a % 2 == 1 and 2 < a <= 257
        span = a // 2 * width
        raw = int.from_bytes(blob[i : i + span], "little")
        codes.extend(
            (raw >> (j * width)) & ((1 << width) - 1) for j in range(8 * (a // 2))
        )
        i += span
    assert i == len(blob) and codes[:n] == list(range(n)) and len(codes) - n < 8


def build(i, s):
    rec = FILES["files"][i]
    d = layout(rec)
    c = d.row_group(0).column(d.schema.names.index("audio"))
    lo, hi, _ = s["intervals"]["audio"]
    assert sha(footer(rec)) == s["intervals"]["footer"][2]
    assert c.dictionary_page_offset == lo and c.total_compressed_size == hi - lo
    assert c.compression == "ZSTD" and c.num_values == s["rows"]
    assert not c.statistics.null_count
    at = c.data_page_offset
    magic = b"\x28\xb5\x2f\xfd"
    time.sleep(0.48)
    u = block(rec, lo, lo + 4096)
    time.sleep(0.48)
    v = block(rec, at, at + 4096)
    h = u.index(magic)
    k = v.index(magic)
    one = zstd.get_frame_parameters(u[h:])
    lookup = zstd.get_frame_parameters(v[k:])
    assert (
        8 <= h <= 48
        and 8 <= k <= 48
        and one.window_size <= 2**20
        and lookup.content_size <= 4096
    )
    frame = zstd.ZstdDecompressor().decompressobj()
    raw = frame.decompress(v[k:])
    assert frame.eof and len(raw) == lookup.content_size
    n = min(1024, s["rows"])
    order(raw, n)
    m = s["rows"] - n
    result = [
        dict(row=s["base"], count=n, a=lo + h, b=at, plain=False, out=one.content_size)
    ]
    if m:
        start = len(v) - len(frame.unused_data)
        j = v.index(magic, start)
        two = zstd.get_frame_parameters(v[j:])
        assert 8 <= j - start <= 48 and two.window_size <= 2**20
        result.append(
            dict(
                row=s["base"] + n,
                count=m,
                a=at + j,
                b=hi,
                plain=True,
                out=two.content_size,
            )
        )
    assert sum(r["out"] for r in result) > s["rows"] * 1_200_000
    return dict(shard=i, first=sha(u), next=sha(v), frames=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    pages = []
    for i, rec in enumerate(read(HERE / "parts.json")):
        r = build(i, rec)
        print(i, [(a["count"], a["b"] - a["a"]) for a in r["frames"]], flush=True)
        pages.append(r)
    path = HERE / "frames.json"
    if a.record:
        with path.open("x") as f:
            json.dump(pages, f, indent=2, sort_keys=True)
            f.write("\n")
    assert read(path) == pages
    print(
        "All",
        sum(t["count"] for r in pages for t in r["frames"]),
        "dictionary and plain addresses verified",
    )
