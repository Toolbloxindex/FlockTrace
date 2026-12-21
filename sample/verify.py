"""Independent references in the authors' public GitHub sample at a fixed commit."""

import re, json, time, io, warnings, argparse, hashlib
from pathlib import Path
from collections import Counter
import requests
import numpy as np
from scipy.io import wavfile

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
CACHE = PROJECT / "cache" / "sample"
COMMIT = "119b59088cba9b4b873a081152d7bb8bacb21f65"
ROOT = (
    "https://raw.githubusercontent.com/marisbasha/v33da/"
    + COMMIT
    + "/data/v33da_sample/"
)
INVENTORY = HERE / "files.json"
SEAL = HERE / "manifest.json"
PLAN = HERE / "plan.lock.json"
REPORT = HERE / "matches.json"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def save(p, v):
    with p.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(v, f, allow_nan=False, indent=2, sort_keys=True)
        f.write("\n")


def read(p):
    return json.loads(p.read_bytes())


def validated():
    d = read(INVENTORY)
    assert len(d) == len({r["path"] for r in d}) == 101
    for v in d:
        assert re.fullmatch(
            r"audio/juvExpBP0[125]/BP_[\d_-]+\.wav|v33da_sample\.parquet", v["path"]
        )
        assert re.fullmatch("[a-f0-9]{40}", v["git"]) and 500 < v["size"] < 1_000_000
    return d


def source():
    return {
        f: sha((PROJECT / f).read_bytes())
        for f in [
            "sample/verify.py",
            "sample/files.json",
            "sample/PROTOCOL.md",
            "bench/crosswalk.npz",
            "bench/waveforms.npz",
            "bench/recovered.json",
        ]
    }


def guard():
    assert read(SEAL) == source()
    assert sha(SEAL.read_bytes()) in read(PLAN)["snapshot"]["command"]


def index():
    m = np.load(PROJECT / "bench" / "crosswalk.npz", allow_pickle=False)
    names = m["path"].astype(str)
    assert len(set(names)) == len(names) == 33625
    return {n: (i, int(v)) for i, (n, v) in enumerate(zip(names, m["size"]))}


def lookup(r):
    return CACHE / r["git"]


def check(b, r):
    assert len(b) == r["size"]
    # Compare against the Git object ID from the source tree.
    assert (
        hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest()
        == r["git"]
    )


def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    total = 0
    with requests.Session() as s:
        for i, r in enumerate(validated()):
            dest = lookup(r)
            if dest.exists():
                check(dest.read_bytes(), r)
                continue
            for retry in range(3):
                time.sleep(0.65 if retry == 0 else 8)
                n = r["size"] + 1
                if total + n > 12_000_000:
                    raise RuntimeError("request ceiling")
                total += n
                try:
                    with s.get(
                        ROOT + r["path"],
                        timeout=(8, 36),
                        stream=True,
                        headers={"Accept-Encoding": "identity"},
                    ) as reply:
                        if reply.status_code in (408, 500, 502, 503, 504):
                            continue
                        if reply.status_code != 200:
                            raise ValueError(("http", reply.status_code))
                        b = reply.raw.read(n)
                except requests.RequestException:
                    continue
                check(b, r)
                with dest.open("xb") as f:
                    f.write(b)
                break
            else:
                raise RuntimeError(("retries", i))
            if i % 20 == 19:
                print("verified files", i + 1, flush=True)
    print("sample fetched, request bound", total, flush=True)


def audio():
    w = read(PROJECT / "bench" / "recovered.json")
    assert w["n"] == 33625
    x = np.load(PROJECT / "bench" / "waveforms.npz", allow_pickle=False)
    ids = index()
    items = []
    for r in validated():
        if not r["path"].endswith(".wav"):
            continue
        path = r["path"]
        row, n = ids[path]
        b = lookup(r).read_bytes()
        check(b, r)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", wavfile.WavFileWarning)
            hz, y = wavfile.read(io.BytesIO(b))
        assert (
            hz == 24414
            and y.dtype == np.float32
            and y.ndim == 2
            and y.shape[1] == 5
            and np.isfinite(y).all()
        )

        def code(v):
            return sha(np.ascontiguousarray(v.T, dtype="<f4").tobytes())

        target = x["sha"][row].tobytes().hex()
        items.append(
            dict(
                row=row,
                group=int(path.split("/")[1][-1]),
                source=Path(path).stem.rsplit("_", 1)[0],
                path=path,
                listed=bool(n),
                git=r["git"],
                size=len(b),
                sha256=sha(b),
                prediction=target,
                observed=code(y),
                n=len(y),
                predicted_n=int(x["n"][row, 0]),
                exact=bool(len(y) == x["n"][row, 0] and code(y) == target),
                rolled=code(np.roll(y, 1, axis=0)) == target,
                backward=code(y[:, ::-1]) == target,
            )
        )
    return items


def summary(d):
    assert len({r["path"] for r in d}) == len(d) == 100

    def stats(x):
        return dict(
            n=len(x),
            recordings=len({r["source"] for r in x}),
            groups=dict(Counter(str(r["group"]) for r in x)),
            exact=sum(r["exact"] for r in x),
            rolled=sum(r["rolled"] for r in x),
            backward=sum(r["backward"] for r in x),
        )

    s = dict(
        missing=stats([r for r in d if not r["listed"]]),
        listed=stats([r for r in d if r["listed"]]),
        all=stats(d),
    )
    a = s["all"]
    b = s["missing"]
    s["outcome"] = (
        "inconclusive"
        if b["recordings"] < 5
        else "pass"
        if a["exact"] == 100 and a["rolled"] == a["backward"] == 0
        else "stop"
    )
    return s


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument(
        "stage", choices=["list", "freeze", "fetch", "record", "check", "score"]
    )
    mode = a.parse_args().stage
    if mode == "list":
        d = index()
        w = [r["path"] for r in validated() if r["path"].endswith(".wav")]
        for g in [True, False]:
            keys = [t for t in w if bool(d[t][1]) == g]
            print(
                g,
                len(keys),
                len({Path(p).stem.rsplit("_", 1)[0] for p in keys}),
                Counter(p.split("/")[1] for p in keys),
            )
    elif mode == "freeze":
        save(SEAL, source())
        print(sha(SEAL.read_bytes()))
    else:
        guard()
        if mode == "fetch":
            fetch()
        else:
            d = audio() if mode != "score" else read(REPORT)["records"]
            v = dict(records=d, metrics=summary(d))
            if mode == "record":
                save(REPORT, v)
            assert v == read(REPORT)
            print(v["metrics"], sha(REPORT.read_bytes()))
