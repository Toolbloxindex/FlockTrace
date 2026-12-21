"""Fetch column chunks for recording geometry and times only, using the pinned release."""

from layout import FILES, block, layout, ROOT, C
from pathlib import Path
import pyarrow.parquet as pq
import io, hashlib, sys, json, time, collections

sys.path.insert(0, str(ROOT.parent))
from split import groups
from source import save


class Client(io.RawIOBase):
    def __init__(self, item, d, names):
        self.item = item
        self.i = 0
        self.ranges = []
        assert d.num_row_groups == 1
        g = d.row_group(0)
        for k in range(g.num_columns):
            c = g.column(k)
            if c.path_in_schema not in names:
                continue
            i = c.dictionary_page_offset or c.data_page_offset
            self.ranges.append((i, i + c.total_compressed_size))
        assert len(names) == len(self.ranges)

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.i = (0, self.i, self.item["size"])[whence] + offset
        assert 0 <= self.i <= self.item["size"]
        return self.i

    def tell(self):
        return self.i

    def read(self, n=-1):
        a, b = self.i, self.i + n
        assert (a, b) in self.ranges, (a, b, self.ranges)
        chunks = [block(self.item, i, min(i + 900000, b)) for i in range(a, b, 900000)]
        self.i = b
        return b"".join(chunks)


def get(i, names):
    f = FILES["files"][i]
    d = layout(f)
    stream = Client(f, d, names)
    return (
        pq.ParquetFile(stream, metadata=d, pre_buffer=False)
        .read(columns=names, use_threads=False)
        .to_pylist()
    )


def times(i):
    names = [
        "experiment",
        "date",
        "video_stem",
        "n_frames",
        "event_onset_sec",
        "event_offset_sec",
    ]
    if i >= 23:
        names += ["audio_path", "accelerometer_path"]
    return get(i, names)


def main(indices):
    result = []
    for i in indices:
        rows = times(i)
        print(
            i,
            collections.Counter(r["experiment"] for r in rows),
            rows[0]["date"],
            rows[-1]["date"],
            flush=True,
        )
        result += rows
    if len(indices) == 1:
        print(result[0])
    if len(indices) == 28:
        assert len(result) == 33625 + 3784
        save(C / "times.json", result)
        logs = [
            json.loads(line) for line in (C / "requests.jsonl").read_text().splitlines()
        ]
        print("bytes", sum(b - a for k, a, b, h in logs))


if __name__ == "__main__":
    main(list(map(int, sys.argv[1:])) or list(range(28)))
