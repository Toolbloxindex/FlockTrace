"""Verify predicted PCM on a fixed sequence of paired public releases."""

import argparse, io, warnings, re, shutil, time
import numpy as np
import requests
from scipy.io import wavfile
from listing import read, PADS, HERE, dataset
from crop import crop, naive, samples
from selectors_finch import sha, save

LOCK = "b4886f87d3a1ff867020c8a6b01300c870a39e93ed490f001d614ed77265b112"
CONTRACT = HERE / "selection.json"
RECORD = HERE / "pilot.json"
ARCHIVE = PADS / "original"
NAMES = [
    "crop.py",
    "pairs.py",
    "listing.py",
    "selectors_finch.py",
    "selection.json",
    "PROTOCOL.md",
]


def manifest():
    d = {k: sha((HERE / k).read_bytes()) for k in NAMES}
    assert d["selection.json"] == LOCK
    return d


def guard():
    path = HERE / "manifest.json"
    assert read(path) == manifest()
    assert (
        sha(path.read_bytes()) in read(HERE / "plan.lock.json")["snapshot"]["command"]
    )


def selected(group):
    assert group in ["pilot", "confirmation"]
    v = read(CONTRACT)[group]
    assert len(v) == len({r["source"] for r in v}) == (24 if group == "pilot" else 603)
    assert sha(CONTRACT.read_bytes()) == LOCK
    return v


def objects(group):
    for d in selected(group):
        yield False, d["path"], *d["short"]
        if group == "pilot":
            yield True, *d["mirror"]


def fetch(group):
    ARCHIVE.mkdir(exist_ok=True, parents=True)
    records = PADS / (group + ".jsonl")
    used = (
        sum(int(line) for line in records.read_text().splitlines())
        if records.exists()
        else 0
    )
    limit = 92_000_000 if group == "pilot" else 100_000_000
    last = 0.0
    with requests.Session() as s:
        s.headers.update({"Accept-Encoding": "identity"})
        for i, (long, name, n, h) in enumerate(objects(group), 1):
            assert re.fullmatch("[a-f0-9]{64}", h) and 500 < n < (
                2_700_000 if long else 400_000
            )
            assert re.fullmatch(
                ("padded/" if long else "")
                + r"audio/juvExpBP0[125]/BP_[0-9_-]+"
                + ("_p2000" if long else "")
                + r"\.wav",
                name,
            )
            dest = ARCHIVE / h
            if dest.exists():
                assert dest.stat().st_size == n and sha(dest.read_bytes()) == h
                continue
            spec = dataset(long)
            url = spec["source"] + "/resolve/" + spec["revision"] + "/" + name
            for attempt in range(4):
                if used + n + 1 > limit or shutil.disk_usage(PADS).free < 5200000000:
                    raise ValueError("resource")
                time.sleep(max(0, last + 0.5 - time.monotonic()))
                last = time.monotonic()
                used += n + 1
                with records.open("a") as f:
                    f.write(str(n + 1) + "\n")
                try:
                    with s.get(url, stream=True, timeout=(8, 28)) as r:
                        if r.status_code == 429:
                            time.sleep(305)
                            continue
                        if r.status_code in (408, 500, 502, 503, 504):
                            time.sleep(5)
                            continue
                        if r.status_code != 200:
                            raise ValueError((i, r.status_code))
                        data = r.raw.read(n + 1)
                        if len(data) != n:
                            raise IOError("truncated")
                        if sha(data) != h:
                            raise ValueError((i, "sha256"))
                        temp = ARCHIVE / (h + ".part")
                        temp.write_bytes(data)
                        temp.replace(dest)
                        break
                except (requests.RequestException, IOError):
                    time.sleep(2 ** (attempt + 1))
                except Exception as e:
                    if isinstance(e, ValueError):
                        raise
                    raise RuntimeError((i, type(e).__name__)) from None
            else:
                raise RuntimeError(("retries", i))
            if i % 50 == 0:
                print(i, used, flush=True)
    print(group, i, used, "byte bound", flush=True)


def read_wav(n, h):
    b = (ARCHIVE / h).read_bytes()
    assert len(b) == n and sha(b) == h
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", wavfile.WavFileWarning)
        rate, x = wavfile.read(io.BytesIO(b))
    assert (
        rate == 24414
        and x.dtype == np.float32
        and x.shape[1:] == (5,)
        and np.isfinite(x).all()
    )
    return x.T.copy()


def pilot():
    # The short files are not used in choosing the samples.
    forecasts = []
    for d in selected("pilot"):
        x = read_wav(*d["mirror"][1:])
        v = crop(x, d["onset"], d["offset"])
        forecasts.append(
            dict(
                row=d["row"],
                n=v.shape[1],
                pred=samples(v),
                naive=samples(naive(x, d["onset"], d["offset"])),
                rolled=samples(np.roll(v, 1, axis=1)),
            )
        )
    for d, r in zip(selected("pilot"), forecasts, strict=True):
        truth = read_wav(*d["short"])
        r["truth"] = samples(truth)
    counts = {
        k: sum(r[k] == r["truth"] for r in forecasts)
        for k in ["pred", "naive", "rolled"]
    }
    ok = counts["pred"] == 24 and counts["naive"] <= 18 and counts["rolled"] == 0
    print(counts, "PROMISING" if ok else "STOP")
    return dict(counts=counts, clips=forecasts, decision="PROMISING" if ok else "STOP")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["freeze", "fetch", "record", "check"])
    a = p.parse_args()
    if a.stage == "freeze":
        f = HERE / "manifest.json"
        assert not f.exists()
        save(f, manifest())
        print(sha(f.read_bytes()))
        return
    guard()
    if a.stage == "fetch":
        fetch("pilot")
        return
    d = pilot()
    if a.stage == "record":
        assert not RECORD.exists()
        save(RECORD, d)
    assert read(RECORD) == d
    print(sha(RECORD.read_bytes()))


if __name__ == "__main__":
    main()
