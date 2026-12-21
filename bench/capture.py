"""Read the public series once, crop on the source clock and compute calibrated-array inputs."""

import argparse, io, json, re, sys, tempfile, time, hashlib, shutil
from pathlib import Path
import numpy as np
from measure import meter, packet, validate, torch, ROOT
from crop import crop, naive, samples
import requests
import pyarrow.parquet as pq

HERE = ROOT / "bench"
PINS = ROOT / "stream"
INPUTS = [
    "meter.py",
    "recovery/crop.py",
    "stream/files.json",
    "stream/main.json",
    "bench/parts.json",
    "bench/measure.py",
    "bench/capture.py",
]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def signature():
    return {k: sha((ROOT / k).read_bytes()) for k in INPUTS}


def read(p):
    return json.loads(p.read_bytes())


def announce(k, v):
    print("CP", int(k), "C", int(v), flush=True)


PARTS = read(HERE / "parts.json")
LONG = read(PINS / "files.json")
SHORT = read(PINS / "main.json")
CHUNK = 384 * 2**20


def inventory():
    assert LONG["source"] == "https://huggingface.co/datasets/songbirdini/v33da_pp"
    assert SHORT["source"] == "https://huggingface.co/datasets/songbirdini/v33da"
    assert LONG["revision"] == "bfbd233f0e83a1dbb7159f0b830f2e3bda16c3d7"
    assert SHORT["revision"] == "d8c4d256864474d1d58810c25ac9c9c4b01d8db2"
    assert len(SHORT["files"]) == len(PARTS) == 23
    assert (
        sha((HERE / "parts.json").read_bytes())
        == "03196b48ac9ba1e6de1a726a6930d15dd1dc5a4597f435b19fc56b3b5c0b4909"
    )
    for i, rec in enumerate(PARTS):
        assert (
            rec["base"] == i * 1500
            and rec["shard"] == i
            and rec["rows"] == (1500 if i < 22 else 625)
        )
        assert SHORT["files"][i]["name"] == f"v33da-{i:05d}.parquet"
        assert LONG["files"][i]["name"] == f"padded/v33da_pp_padded-{i:05d}.parquet"
        assert set(rec["intervals"]) == {
            "audio",
            "audio_path",
            "event_onset_sec",
            "event_offset_sec",
            "footer",
        }


class Transfer:
    """Bound downloads including unsuccessful responses. Never log redirect strings."""

    def __init__(self, deadline, limit):
        self.client = requests.Session()
        self.client.headers.update({"Accept-Encoding": "identity"})
        self.used = 0
        self.charge = 0
        self.limit = limit
        self.deadline = deadline
        self.last = 0
        self.tries = 0

    def get(self, repo, spec, dest, a, b, complete=False):
        assert 0 <= a < b <= spec["size"]
        url = repo["source"] + "/resolve/" + repo["revision"] + "/" + spec["name"]
        headers = {} if complete else {"Range": f"bytes={a}-{b - 1}"}
        for attempt in range(4):
            self.charge += b - a
            self.tries += 1
            if self.charge > self.limit or time.monotonic() > self.deadline:
                raise RuntimeError("resource stop")
            if attempt:
                time.sleep(min(5 * attempt, 15))
            time.sleep(max(0, self.last + 0.35 - time.monotonic()))
            self.last = time.monotonic()
            dest.seek(a)
            count = 0
            try:
                with self.client.get(
                    url, headers=headers, stream=True, timeout=(10, 75)
                ) as r:
                    if r.status_code == 429:
                        reset = re.search(r"t=(\d+)", r.headers.get("RateLimit", ""))
                        time.sleep(min(int(reset[1]) + 3 if reset else 305, 365))
                        continue
                    if r.status_code in (408, 500, 502, 503, 504):
                        continue
                    if complete:
                        if r.status_code != 200:
                            raise ValueError(("http", r.status_code))
                    elif (
                        r.status_code != 206
                        or r.headers.get("Content-Range")
                        != f"bytes {a}-{b - 1}/{spec['size']}"
                    ):
                        raise ValueError(("range", r.status_code))
                    for buf in r.iter_content(2**20):
                        count += len(buf)
                        if count > b - a or time.monotonic() > self.deadline:
                            raise RuntimeError("length or resource stop")
                        dest.write(buf)
                        self.used += len(buf)
                    if count == b - a:
                        return
            except requests.RequestException:
                if attempt == 3:
                    raise RuntimeError("bounded transfer exhausted") from None
        raise RuntimeError("status or incomplete response")


def get_poses(client):
    # Only identities of files and the ordered candidate positions. No caller fields.
    out = {}
    for i, spec in enumerate(SHORT["files"]):
        f = io.BytesIO()
        client.get(SHORT, spec, f, 0, spec["size"], True)
        assert sha(f.getbuffer()) == spec["sha256"]
        f.seek(0)
        rows = pq.read_table(
            f, columns=["audio_path", "keypoints_3d"], use_threads=False
        )
        for t in rows.to_pylist():
            k = t["audio_path"]
            assert k not in out
            out[k] = t["keypoints_3d"]
        if i % 4 == 0:
            announce(10, i)
    assert len(out) == 33625
    return out


def partial(client, i, dst):
    spec = LONG["files"][i]
    desc = PARTS[i]
    signatures = {}
    if shutil.disk_usage(dst.parent).free < spec["size"] + 4_000_000_000:
        raise RuntimeError("resource stop")
    with dst.open("x+b") as f:
        f.write(b"PAR1")
        f.truncate(spec["size"])
        for name in [
            "footer",
            "audio_path",
            "event_onset_sec",
            "event_offset_sec",
            "audio",
        ]:
            a, b, want = desc["intervals"][name]
            for j in range(a, b, CHUNK):
                client.get(LONG, spec, f, j, min(j + CHUNK, b))
                if name == "audio":
                    announce(11, client.used // 10**6)
            f.flush()
            f.seek(a)
            digest = hashlib.sha256()
            while f.tell() < b:
                buf = f.read(min(4 * 2**20, b - f.tell()))
                assert buf
                digest.update(buf)
            h = digest.hexdigest()
            if want is not None:
                assert h == want
            signatures[name] = h
    return signatures


def clips(table, base, poses, names):
    j = base
    cols = ["audio_path", "event_onset_sec", "event_offset_sec", "audio"]
    for batch in table.iter_batches(columns=cols, batch_size=10, use_threads=False):
        for row in batch.to_pylist():
            name = row["audio_path"]
            assert name.endswith("_p2000.wav")
            names.append(name)
            x = np.load(io.BytesIO(row["audio"]), allow_pickle=False)
            a = float(row["event_onset_sec"])
            b = float(row["event_offset_sec"])
            y = crop(x, a, b)
            p = np.load(io.BytesIO(poses[name[:-10] + ".wav"]), allow_pickle=False)
            control = [samples(naive(x, a, b)), samples(np.roll(y, 1, axis=1))]
            yield (
                (j, y, p, x.shape[1]),
                np.frombuffer(bytes.fromhex("".join(control)), dtype=np.uint8),
            )
            j += 1


def pack(out, device, batch, controls):
    lo = batch[0][0]
    hi = batch[-1][0] + 1
    assert lo % 150 == 0
    data = packet(batch, device)
    validate(data, lo, hi)
    data["controls"] = np.stack(controls)
    b = io.BytesIO()
    np.savez_compressed(b, **data)
    blob = b.getvalue()
    assert 4000 < len(blob) <= 740000
    k = f"packet{lo // 150:03d}.npz"
    assert not (out / k).exists()
    (out / k).write_bytes(blob)
    return k, sha(blob)


def unseal(data, lo, hi):
    with np.load(io.BytesIO(data), allow_pickle=False) as f:
        v = {k: f[k] for k in f.files}
    x = v.pop("controls")
    assert x.dtype == np.uint8 and x.shape == (hi - lo, 64)
    validate(v, lo, hi)
    return dict(v, controls=x)


def process(i, poses, source, out, device, monitor):
    meta = PARTS[i]
    names = []
    batch = []
    controls = []
    written = {}
    scan = pq.ParquetFile(source, memory_map=True, pre_buffer=False)
    assert scan.metadata.num_rows == meta["rows"]
    for row, h in clips(scan, meta["base"], poses, names):
        batch.append(row)
        controls.append(h)
        if len(batch) == 150:
            file, sig = pack(out, device, batch, controls)
            written[file] = sig
            announce(12, row[0] + 1)
            rec = monitor.step(str(row[0] + 1))
            if rec["temperature"] >= 68:
                time.sleep(5)
            batch = []
            controls = []
    if batch:
        file, sig = pack(out, device, batch, controls)
        written[file] = sig
    scan.close()
    assert (
        len(names) == meta["rows"] and sha("\n".join(names).encode()) == meta["paths"]
    )
    return written


def collect(out, ids, device, limit=6500, cap=55_000_000_000):
    if not __debug__:
        raise RuntimeError("Assertions required")
    assert len(set(ids)) == len(ids) and all(0 <= i < 23 for i in ids)
    inventory()
    initial = signature()
    out.mkdir(exist_ok=True, parents=True)
    started = time.monotonic()
    client = Transfer(started + limit, cap)
    meter.prepare(473981)
    monitor = meter.Meter(limit, device)
    announce(1, len(ids))
    poses = get_poses(client)
    metadata = time.monotonic() - started
    for i in ids:
        target = out / f"note{i:02d}.json"
        assert not target.exists()
        announce(9, i)
        tick = time.monotonic()
        with tempfile.TemporaryDirectory(dir=out, prefix="decoded-") as scratch:
            file = Path(scratch) / "columns.parquet"
            columns = partial(client, i, file)
            split = time.monotonic()
            entries = process(i, poses, file, out, device, monitor)
        done = time.monotonic()
        assert signature() == initial
        readings = monitor.step(f"complete-{i}")
        record = dict(
            shard=i,
            n=PARTS[i]["rows"],
            program=initial,
            columns=columns,
            packets=entries,
            bytes=client.used,
            bound=client.charge,
            requests=client.tries,
            pose_seconds=metadata,
            seconds=dict(
                fetch=split - tick, process=done - split, elapsed=done - started
            ),
            wall=readings["wall"],
            peak_temperature=max(r["temperature"] for r in monitor.points),
            allocated=max(r["allocated"] for r in monitor.points),
            numpy=np.__version__,
            torch=str(torch.__version__),
            python=sys.version.split()[0],
            hardware=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        )
        temp = out / f"finished{i:02d}.part"
        temp.write_bytes((json.dumps(record, sort_keys=True, indent=2) + "\n").encode())
        temp.replace(target)
        announce(14, i)
    print(
        "Training complete",
        sha(json.dumps(initial, sort_keys=True).encode()),
        round(time.monotonic() - started, 3),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true", required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--shards", type=int, nargs="+", default=list(range(23)))
    a = p.parse_args()
    collect(a.output, a.shards, a.device, limit=28800)
