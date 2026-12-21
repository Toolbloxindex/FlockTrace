"""Small local development sample from the public WAV mirror."""

import json, re, time, io, hashlib, requests, shutil, warnings
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from layout import C, ROOT, FILES


def cases():
    f = ROOT / "sample.json"
    if f.exists():
        return json.loads(f.read_bytes())
    index = json.loads((C / "juvExpBP01.json").read_bytes())
    avail = {r["path"]: [r["lfs"]["oid"], r["size"]] for r in index}
    a = json.loads((ROOT / "anchors.json").read_bytes())
    result = {}
    for part, n in [("train", 144), ("tune", 40)]:
        rows = [
            (j, "overlap_padded/" + p, *avail["overlap_padded/" + p])
            for j, p, *_ in a["cases"][part]
            if "overlap_padded/" + p in avail
        ]
        rows.sort(key=lambda r: r[2])
        result[part] = rows[:n]
        assert len(result[part]) == n
    f.write_bytes((json.dumps(result, indent=2) + "\n").encode())
    return result


def read(part):
    assert part in ["train", "tune"]
    for j, key, digest, size in cases()[part]:
        raw = (C / (digest + ".wav")).read_bytes()
        assert len(raw) == size and hashlib.sha256(raw).hexdigest() == digest
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", wavfile.WavFileWarning)
            rate, x = wavfile.read(io.BytesIO(raw))
        assert (
            x.dtype == np.float32
            and rate == 24414
            and x.shape[1:] == (5,)
            and np.isfinite(x).all()
        )
        yield j, x.T.copy()


def fetch():
    C.mkdir(parents=True, exist_ok=True)
    total = 0
    f = C / "mirror.jsonl"
    if f.exists():
        total = sum(int(line) for line in f.read_text().splitlines())
    with requests.Session() as s:
        for part, rows in cases().items():
            for i, (j, key, digest, size) in enumerate(rows):
                assert re.fullmatch(
                    "overlap_padded/audio/juvExpBP01/BP_[0-9_-]+_p2000.wav", key
                )
                assert re.fullmatch("[a-f0-9]{64}", digest) and size < 2700000
                t = C / (digest + ".wav")
                if t.exists():
                    continue
                for attempt in range(3):
                    total += size + 1
                    if total > 485000000 or shutil.disk_usage(C).free < 5200000000:
                        raise ValueError("resource")
                    with f.open("a") as log:
                        log.write(str(size + 1) + "\n")
                    u = FILES["source"] + "/resolve/" + FILES["revision"] + "/" + key
                    time.sleep(0.28)
                    try:
                        with s.get(u, stream=True, timeout=(8, 30)) as x:
                            if x.status_code == 429:
                                time.sleep(305)
                                continue
                            if x.status_code != 200:
                                raise ValueError((x.status_code, i))
                            raw = x.raw.read(size + 1)
                            if len(raw) != size:
                                raise IOError("short")
                            assert hashlib.sha256(raw).hexdigest() == digest
                            t.write_bytes(raw)
                            break
                    except (requests.RequestException, IOError):
                        time.sleep(5)
                else:
                    raise RuntimeError("attempt ceiling")
                if i % 24 == 0:
                    print(part, i, total, flush=True)
            print(part, sum(1 for _ in read(part)), total, flush=True)


if __name__ == "__main__":
    fetch()
