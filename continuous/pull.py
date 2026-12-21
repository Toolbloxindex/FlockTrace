"""Read one member of the public, versioned BirdPark archive using bounded HTTP ranges."""

from pathlib import Path
import sys, hashlib, time, zlib, json, os, struct, tempfile, shutil, re
import requests, argparse

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
CACHE = PROJECT / "cache" / "birdpark"
INDEX = json.loads((HERE / "directory.json").read_bytes())
BASE = "https://zenodo.org/records/13144875/files/Data.zip"
LENGTH = 12335536947
SEGMENT = 24 * 2**20


def crc(path):
    value = 0
    with path.open("rb") as f:
        for v in iter(lambda: f.read(2**20), b""):
            value = zlib.crc32(v, value)
    return value


def check(path, i):
    v = INDEX[i]
    if path.stat().st_size != v[2] or crc(path) != v[-1]:
        raise ValueError("record size or CRC32")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def target(i):
    assert i in range(len(INDEX))
    name, offset, size, packed, codec, c = INDEX[i]
    assert (
        codec == 8
        and 0 <= offset < LENGTH
        and 0 < size < 710_000_000
        and 0 < packed < 710_000_000
    )
    assert re.fullmatch(r"(?:juv|cop)ExpBP[0-9]{2}/BP_[0-9_-]+\.(?:mp4|h5)", name)
    return CACHE / Path(name).name


class Reader:
    def __init__(self, deadline, limit):
        self.until = time.monotonic() + deadline
        self.limit = limit
        self.used = 0
        self.reqs = 0
        self.cli = requests.Session()

    def pull(self, i, start, end):
        # Keep each range request a literal subset of the one published ZIP entry.
        if (PROJECT / "PAUSE").exists() or time.monotonic() > self.until:
            raise RuntimeError("limit reached")
        if self.used + end - start + 1 > self.limit:
            raise RuntimeError("byte ceiling")
        if self.reqs:
            time.sleep(1.15)
        self.reqs += 1
        with self.cli.get(
            BASE + "?download=1",
            headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
            stream=True,
            timeout=(12, 85),
        ) as r:
            if r.status_code == 429:
                raise RuntimeError("rate limited")
            if (
                r.status_code != 206
                or r.headers.get("Content-Range") != f"bytes {start}-{end}/{LENGTH}"
            ):
                raise ValueError(
                    ("range", r.status_code, r.headers.get("Content-Range"))
                )
            if r.headers.get("Content-Encoding", "identity") != "identity":
                raise RuntimeError("unexpected encoding")
            expected = end - start + 1
            self.used += expected
            b = r.raw.read(expected + 1)
            if len(b) != expected:
                raise ValueError("incomplete range")
            return b

    def data(self, i, start, end):
        for retry in range(3):
            try:
                return self.pull(i, start, end)
            except (OSError, requests.RequestException, ValueError) as e:
                print(
                    "read",
                    i,
                    type(e).__name__,
                    str(e)[:95] if isinstance(e, ValueError) else "",
                    flush=True,
                )
                if retry == 2:
                    raise
                time.sleep(3 + retry * 6)

    def get(self, i):
        path = target(i)
        if path.exists():
            return check(path, i)
        CACHE.mkdir(parents=True, exist_ok=True)
        name, offset, size, packed, codec, crc_expected = INDEX[i]
        if shutil.disk_usage(CACHE).free < 5_100_000_000 + size + packed:
            raise RuntimeError("free disk guard")
        # The tail of the header can include ZIP64 extra data. Read the name and fields from the first range.
        part = path.with_suffix(path.suffix + ".part")
        stop = INDEX[i + 1][1] if i + 1 < len(INDEX) else LENGTH - 65536
        if i + 1 == len(INDEX):
            stop = min(LENGTH, offset + packed + 1024)
        if not part.exists():
            first = self.data(i, offset, min(offset + SEGMENT, stop) - 1)
            if first[:4] != b"PK\x03\x04":
                raise ValueError("header")
            fields = struct.unpack_from("<HHHHHIIIHH", first, 4)
            assert fields[2] == codec and fields[1] & 1 == 0
            n, q = fields[-2:]
            assert n == len(name) and first[30 : 30 + n] == name.encode()
            with part.open("xb") as g:
                g.write(first[: min(len(first), packed + 30 + n + q)])
        with part.open("rb") as g:
            first = g.read(2048)
        assert first[:4] == b"PK\x03\x04"
        n, q = struct.unpack_from("<HH", first, 26)
        assert first[30 : 30 + n] == name.encode()
        total = 30 + n + q + packed
        assert offset + total <= stop and part.stat().st_size <= total
        while part.stat().st_size < total:
            at = part.stat().st_size
            block = self.data(i, offset + at, offset + min(at + SEGMENT, total) - 1)
            with part.open("ab") as g:
                g.write(block)
            print(
                "segment",
                i,
                part.stat().st_size,
                total,
                self.reqs,
                self.used,
                flush=True,
            )
        # No ZIP extraction or caller-supplied path. Count and check bytes before moving the validated file.
        decode = zlib.decompressobj(-15)
        with (
            tempfile.NamedTemporaryFile(
                dir=CACHE, prefix="expand-", delete=False
            ) as tmp,
            part.open("rb") as g,
        ):
            src = Path(tmp.name)
            g.seek(30 + n + q)
            for block in iter(lambda: g.read(2**20), b""):
                chunk = decode.decompress(block, min(16 * 2**20, size + 1 - tmp.tell()))
                if decode.unconsumed_tail:
                    raise ValueError("expansion limit")
                if tmp.tell() + len(chunk) > size:
                    raise ValueError("larger than advertised")
                tmp.write(chunk)
            assert decode.eof and decode.unused_data == b""
        tag = check(src, i)
        if path.exists():
            raise FileExistsError(path)
        src.replace(path)
        part.unlink()
        return tag


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--fetch", action="store_true")
    a.add_argument("index", type=int, nargs="+", choices=range(len(INDEX)))
    o = a.parse_args()
    maxbytes = min(
        3_300_000_000, round(sum(INDEX[x][3] for x in o.index) * 1.3) + 50_000_000
    )
    cli = Reader(3400, maxbytes)
    start = time.monotonic()
    for i in o.index:
        tag = cli.get(i) if o.fetch else check(target(i), i)
        print(
            "checked", i, tag, cli.used, round(time.monotonic() - start, 2), flush=True
        )
