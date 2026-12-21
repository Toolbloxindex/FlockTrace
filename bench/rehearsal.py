"""Run a tiny stand-in column store assembled from the 24 public pilot pairs."""

from capture import sha, meter, clips, pack, unseal, inventory, signature
import argparse, io, tempfile, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import pyarrow as pa
from pairs import selected, read_wav
from crop import samples
from listing import ORD, dataset
from pairs import ARCHIVE


def rehearsal(use_gpu):
    inventory()
    print("Program files", len(signature()))
    keys = selected("pilot")
    agreed = {v["path"] for v in keys}
    poses = {}
    for spec in dataset(False)["files"]:
        f = ORD / spec["name"]
        assert sha(f.read_bytes()) == spec["sha256"]
        for r in pq.read_table(
            f,
            columns=["audio_path", "keypoints_3d"],
            filters=[("audio_path", "in", list(agreed))],
        ).to_pylist():
            poses[r["audio_path"]] = r["keypoints_3d"]
    rows = []
    for r in keys:
        b = io.BytesIO()
        np.save(b, read_wav(*r["mirror"][1:]), allow_pickle=False)
        rows.append(
            dict(
                audio_path=r["mirror"][0][7:],
                event_onset_sec=r["onset"],
                event_offset_sec=r["offset"],
                audio=b.getvalue(),
            )
        )
    buf = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist(rows), buf, compression="zstd")
    table = pq.ParquetFile(pa.BufferReader(buf.getvalue()))
    names = []
    batch = list(clips(table, 0, poses, names))
    assert len(batch) == 24
    for v, r in zip(batch, keys, strict=True):
        assert samples(v[0][1]) == samples(read_wav(*r["short"]))
    meter.prepare(473981)
    prev = None
    for device in ["cpu"] + (["cuda"] if use_gpu else []):
        mon = meter.Meter(180, device)
        t = time.monotonic()
        with tempfile.TemporaryDirectory(dir=ARCHIVE) as scratch:
            loc = Path(scratch)
            p, h = pack(loc, device, [v[0] for v in batch], [v[1] for v in batch])
            out = (loc / p).read_bytes()
            assert sha(out) == h
            data = unseal(out, 0, 24)
        if prev is not None:
            for k in data:
                if k in ["level", "s", "q"]:
                    print(
                        k,
                        "unequal",
                        int((prev[k] != data[k]).sum()),
                        "max",
                        float(abs(prev[k].astype(float) - data[k]).max()),
                    )
                else:
                    assert np.array_equal(prev[k], data[k])
        prev = data
        print(
            device,
            len(out),
            round(time.monotonic() - t, 4),
            mon.step("pass")["temperature"],
        )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--gpu", action="store_true")
    rehearsal(a.parse_args().gpu)
