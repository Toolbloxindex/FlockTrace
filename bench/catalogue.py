"""Recover pinned row-to-URL maps and the minimum necessary column ranges."""

import sys, json, hashlib, argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stream"))
from layout import footer, layout, block, FILES
from timeline import get


def sha(x):
    return hashlib.sha256(x).hexdigest()


META = HERE / "parts.json"
COLUMNS = ["audio", "audio_path", "event_onset_sec", "event_offset_sec"]


def build():
    shards = []
    seen = set()
    offset = 0
    for i, rec in enumerate(FILES["files"][:23]):
        a = layout(rec)
        t = footer(rec)
        assert a.num_row_groups == 1 and a.num_rows == (1500 if i < 22 else 625)
        cells = {}
        for name in COLUMNS:
            c = a.row_group(0).column(a.schema.names.index(name))
            assert c.num_values == a.num_rows and c.statistics.null_count == 0
            start = c.dictionary_page_offset or c.data_page_offset
            stop = start + c.total_compressed_size
            assert 4 < start < stop < rec["size"] - len(t)
            cells[name] = [
                start,
                stop,
                None if name == "audio" else sha(block(rec, start, stop)),
            ]
        cells["footer"] = [rec["size"] - len(t), rec["size"], sha(t)]
        names = [r["audio_path"] for r in get(i, ["audio_path"])]
        assert len(names) == len(set(names)) == a.num_rows
        assert not seen.intersection(names)
        seen.update(names)
        shards.append(
            dict(
                shard=i,
                rows=a.num_rows,
                base=offset,
                intervals=cells,
                paths=sha("\n".join(names).encode()),
            )
        )
        offset += a.num_rows
    return shards


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    d = build()
    if a.record:
        assert not META.exists()
        META.write_bytes((json.dumps(d, sort_keys=True, indent=2) + "\n").encode())
    assert d == json.loads(META.read_bytes())
    print(
        "Names",
        sum(r["rows"] for r in d),
        "bytes",
        sum(b - a for r in d for a, b, h in r["intervals"].values()),
        "digest",
        sha(META.read_bytes()),
    )
