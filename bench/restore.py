"""Stream selected audio rows from pinned V33DA++ and restore verified V33DA crops.

Dry run unless --fetch is given. Indices always start at zero. No caller labels,
accelerometers, video or API credentials are used.
"""

import argparse, io, time, struct, warnings
from pathlib import Path
import numpy as np
from indexed import HERE, PROJECT, arrays, read, sha, checked, PATHS, waveforms, HASHES
from crop import crop, samples
from scipy.io import wavfile

MIB = 2**20


def exact(s, n):
    if not 0 < n <= 3 * MIB:
        raise ValueError("Unsupported frame length")
    b = s.read(n)
    if len(b) != n:
        raise EOFError("Short decoded page")
    return b


class Range:
    """A forward reader confined to one pinned little-endian array page."""

    def __init__(self, src, item, frame, client, quota):
        self.cursor = frame["a"]
        self.end = frame["b"]
        self.size = item["size"]
        self.client = client
        self.quota = quota
        self.url = src["source"] + "/resolve/" + src["revision"] + "/" + item["name"]
        self.buf = b""

    def fetch(self):
        start = self.cursor
        end = min(start + 48 * MIB, self.end)
        n = end - start
        if n <= 0:
            raise ValueError("Empty range")
        # Never request the next page. If the selection ends early, unused prefix bytes
        # are still charged in the transfer accounting.
        import requests

        for attempt in range(3):
            cap = self.quota["limit"] - self.quota["requested"]
            if n > cap:
                raise RuntimeError(
                    "Transfer cap reached. Resume with the same selection."
                )
            time.sleep(max(0, self.quota["then"] + 0.45 - time.monotonic()))
            self.quota["then"] = time.monotonic()
            self.quota["requested"] += n
            try:
                with self.client.get(
                    self.url,
                    headers={
                        "Range": f"bytes={start}-{end - 1}",
                        "Accept-Encoding": "identity",
                    },
                    stream=True,
                    timeout=(8, 70),
                ) as r:
                    if r.status_code == 429:
                        raise RuntimeError("Rate limited. Pause before resuming.")
                    if r.status_code in (408, 500, 502, 503, 504):
                        time.sleep(4 + attempt * 3)
                        continue
                    if (
                        r.status_code != 206
                        or r.headers.get("Content-Range")
                        != f"bytes {start}-{end - 1}/{self.size}"
                    ):
                        raise ValueError(f"Unsupported byte range {r.status_code}")
                    data = r.raw.read(n + 1)
                    if len(data) == n:
                        self.cursor = end
                        return memoryview(data)
            except requests.RequestException:
                if attempt == 2:
                    raise RuntimeError("Request failed") from None
                time.sleep(3 + attempt * 3)
        raise RuntimeError("Incomplete data")

    def read(self, n):
        if not self.buf:
            if self.cursor == self.end:
                return b""
            self.buf = self.fetch()
        out = self.buf[:n]
        self.buf = self.buf[len(out) :]
        return bytes(out)


def clip_values(stream, frame, want):
    if frame["plain"]:
        # Exactly one RLE run of all non-null definition levels in these pages.
        n = struct.unpack("<I", exact(stream, 4))[0]
        if n != 3:
            raise ValueError("Definitions")
        code = 2 * frame["count"]
        if exact(stream, 3) != bytes([128 | (code & 127), code >> 7, 1]):
            raise ValueError("Unexpected definitions")
    for j in range(frame["row"], max(want) + 1):
        n = struct.unpack("<I", exact(stream, 4))[0]
        data = exact(stream, n)
        if j in want:
            arr = np.load(io.BytesIO(data), allow_pickle=False)
            if (
                arr.dtype != np.float32
                or arr.ndim != 2
                or arr.shape[0] != 5
                or arr.shape[1] >= 130000
            ):
                raise ValueError("Unexpected published array")
            yield j, arr


def verify_wav(path, expect):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", wavfile.WavFileWarning)
        rate, x = wavfile.read(path)
    if (
        rate != 24414
        or x.dtype != np.float32
        or x.ndim != 2
        or x.shape[1] != 5
        or samples(x.T) != expect
    ):
        raise ValueError(
            f"Existing or written WAV fails sample verification at {getattr(path, 'name', 'memory')}"
        )


def write(path, a, h):
    if samples(a) != h:
        raise ValueError("Reconstruction differs from reference extraction")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        verify_wav(path, h)
        return
    buffer = io.BytesIO()
    wavfile.write(buffer, 24414, a.T.copy())
    buffer.seek(0)
    verify_wav(buffer, h)
    with path.open("xb") as f:
        f.write(buffer.getbuffer())
    verify_wav(path, h)


def inventory():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    meta = read(HERE / "additional.json")
    assert (
        sha(PATHS.read_bytes()) == meta["mapping"]
        and sha(HASHES.read_bytes()) == meta["table"]
    )
    idx = arrays(PATHS)
    names = checked(idx)
    refs = waveforms()
    src = read(PROJECT / "stream" / "files.json")
    assert src["source"] == "https://huggingface.co/datasets/songbirdini/v33da_pp"
    assert src["revision"] == "bfbd233f0e83a1dbb7159f0b830f2e3bda16c3d7"
    pages = read(HERE / "frames.json")
    parts = read(HERE / "parts.json")
    assert len(parts) == len(pages) == 23
    for i, r in enumerate(pages):
        assert (
            r["shard"] == i
            and src["files"][i]["name"] == f"padded/v33da_pp_padded-{i:05d}.parquet"
        )
        start, end, _ = parts[i]["intervals"]["audio"]
        count = 0
        for frame in r["frames"]:
            assert start <= frame["a"] < frame["b"] <= end
            assert frame["row"] == parts[i]["base"] + count
            count += frame["count"]
        assert count == parts[i]["rows"]
    return idx, names, refs, src, pages


def indices(args, names, idx):
    wanted = set()
    if args.row:
        wanted.update(args.row)
    elif args.legacy:
        reverse = np.argsort(idx["legacy"])
        if not all(0 <= j < len(reverse) for j in args.legacy):
            raise ValueError("Original index")
        wanted.update(map(int, reverse[args.legacy]))
    elif args.path:
        where = {v: i for i, v in enumerate(names)}
        wanted.update(where[k] for k in args.path)
    else:
        if args.shard is None and not args.missing:
            raise ValueError(
                "Choose a clip or shard. Use --missing for all unlisted audio."
            )
        wanted = set(range(len(names)))
    if not all(0 <= j < len(names) for j in wanted):
        raise ValueError("Padded index")
    return sorted(
        j
        for j in wanted
        if (args.shard is None or j // 1500 == args.shard)
        and (not args.missing or idx["size"][j] == 0)
    )


def recover(args):
    idx, names, refs, src, pages = inventory()
    wanted = indices(args, names, idx)

    def digest(j):
        return bytes(refs["sha"][j]).hex()

    pending = set()
    for j in wanted:
        p = args.output / names[j]
        if p.exists():
            verify_wav(p, digest(j))
        else:
            pending.add(j)
    todo = []
    for page in pages:
        for frame in page["frames"]:
            group = pending.intersection(
                range(frame["row"], frame["row"] + frame["count"])
            )
            if group:
                todo.append((page["shard"], frame, group))
    assert sum(len(group) for _, __, group in todo) == len(pending)
    upper = sum(b["b"] - b["a"] for _, b, __ in todo)
    print(
        f"{len(wanted)} requested, {len(wanted) - len(pending)} already verified, {len(todo)} compressed blocks"
    )
    print(
        f"At most {upper:,} bytes in one pass excluding retries. Streaming can end sooner."
    )
    if len(wanted) <= 20 or args.list:
        for j in wanted:
            print(
                j,
                int(idx["legacy"][j]),
                "listed" if idx["size"][j] else "derived only",
                names[j],
                digest(j),
            )
    if not args.fetch or not todo:
        return
    import requests, zstandard as zstd

    quota = dict(requested=0, limit=int(args.cap_gib * 2**30), then=0)
    with requests.Session() as client:
        for shard, frame, group in todo:
            c = Range(src, src["files"][shard], frame, client, quota)
            with zstd.ZstdDecompressor(max_window_size=2**20).stream_reader(
                c, closefd=False, read_across_frames=False
            ) as reader:
                for j, arr in clip_values(reader, frame, group):
                    y = crop(arr, *idx["time"][j].astype(float))
                    if list(refs["n"][j]) != [y.shape[1], arr.shape[1]]:
                        raise ValueError("Unexpected crop length")
                    write(args.output / names[j], y, digest(j))
                    pending.remove(j)
            print(
                f"Shard {shard}, {len(group)} written. {len(pending)} left, {quota['requested']:,} bytes requested",
                flush=True,
            )
    assert not pending


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--row", type=int, nargs="+", help="Padded release row indices")
    g.add_argument(
        "--legacy", type=int, nargs="+", help="Original release Parquet row indices"
    )
    g.add_argument("--path", nargs="+", help="Exact original audio paths")
    p.add_argument(
        "--missing",
        action="store_true",
        help="Restrict to paths missing in the pinned short release",
    )
    p.add_argument("--shard", type=int, choices=range(23))
    p.add_argument("--output", type=Path, default=PROJECT / "cache" / "restored")
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--list", action="store_true", help="Print all selected paths")
    p.add_argument(
        "--cap-gib",
        type=float,
        default=4,
        help="Request cap including retries for this invocation",
    )
    recover(p.parse_args())


if __name__ == "__main__":
    cli()
