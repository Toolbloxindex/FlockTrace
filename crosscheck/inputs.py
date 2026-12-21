"""Independent WAV inputs. Choose one mirror file per source using the lowest SHA-256."""

from pathlib import Path
from urllib.parse import unquote
from collections import defaultdict
import hashlib, json, re, requests, time, argparse, shutil
import numpy as np
from scipy.io import wavfile
import warnings, io

HERE = Path(__file__).resolve().parent
S = HERE.parent / "stream"
C = HERE.parent / "cache" / "crosscheck"
SOURCES = {True: "files", False: "main"}
BIRDS = {"pilot": "juvExpBP01", "bp02": "juvExpBP02"}
CASES = HERE / "files.json"
MAX_BYTES = 450_000_000


def sha(b):
    return hashlib.sha256(b).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def dataset(long):
    v = load(S / (SOURCES[long] + ".json"))
    assert v["source"] == "https://huggingface.co/datasets/songbirdini/v33da" + (
        "_pp" if long else ""
    )
    assert re.fullmatch("[a-f0-9]{40}", v["revision"])
    return v["source"], v["revision"]


def index(bird, long):
    source, rev = dataset(long)
    folder = ("overlap_padded/" if long else "") + "audio/" + bird
    url = (
        source.replace(".co/datasets/", ".co/api/datasets/")
        + "/tree/"
        + rev
        + "/"
        + folder
        + "?recursive=false&expand=false"
    )
    key = url.split("?")[0] + "?"
    cache = (
        HERE.parent / "cache" / ("layout" if long else "ordinary") / (bird + ".json")
    )
    if cache.exists():
        data = load(cache)
    else:
        data = []
        for _ in range(24):
            r = requests.get(url, timeout=(8, 30))
            if r.status_code != 200:
                raise ValueError(r.status_code)
            data.extend(r.json())
            url = r.links.get("next", {}).get("url")
            if not url:
                break
            assert unquote(url).startswith(key)
            time.sleep(0.5)
        assert not url
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(json.dumps(data).encode())
    table = {}
    for v in data:
        p = v["path"]
        h = v["lfs"]["oid"]
        n = v["size"]
        assert p.startswith(folder + "/") and p not in table and n == v["lfs"]["size"]
        assert re.fullmatch("[a-f0-9]{64}", h)
        table[p] = [p, n, h]
    return table


def choose():
    a = load(S / "anchors.json")["cases"]
    event = load(S / "events.json")
    result = {}
    for k, bird in BIRDS.items():
        w = index(bird, True)
        s = index(bird, False)
        by = defaultdict(list)
        for j, path, t, _ in a[k]:
            rows = event[str(j)]
            src = rows[0]["source"]
            assert all(e["source"] == src for e in rows)
            path = "overlap_padded/" + path
            by[src]
            if path in w:
                short = [
                    [r["a"], r["b"], *s[r["path"]]] for r in rows if r["path"] in s
                ]
                by[src].append(
                    dict(
                        j=j,
                        onset=t,
                        long=w[path],
                        short=short,
                        missing=len(rows) - len(short),
                    )
                )
        rows = [min(v, key=lambda r: r["long"][2]) for _, v in sorted(by.items()) if v]
        result[k] = dict(
            windows=rows, unavailable=[p for p, v in sorted(by.items()) if not v]
        )
        print(
            k,
            len(by),
            len(rows),
            sum(len(x["short"]) for x in rows),
            sum(x["missing"] for x in rows),
        )
    return result


def manifest():
    if CASES.exists():
        raise FileExistsError(CASES)
    CASES.write_bytes((json.dumps(choose(), indent=2, sort_keys=True) + "\n").encode())
    print("sha256", sha(CASES.read_bytes()), "bytes", sum(t[2] for t in objects()))


def objects():
    seen = set()
    for part, bird in BIRDS.items():
        for r in load(CASES)[part]["windows"]:
            for long, row in [(True, r["long"]), *((False, x[2:]) for x in r["short"])]:
                path, n, h = row
                assert re.fullmatch(
                    ("overlap_padded/" if long else "")
                    + "audio/"
                    + bird
                    + r"/BP_[0-9_-]+"
                    + ("_p2000" if long else "")
                    + r"\.wav",
                    path,
                )
                assert re.fullmatch("[a-f0-9]{64}", h) and 500 < n < (
                    2700000 if long else 400000
                )
                if h in seen:
                    continue
                seen.add(h)
                yield long, path, n, h


def raw(entry):
    path, n, h = entry
    buf = (C / h).read_bytes()
    assert len(buf) == n and sha(buf) == h
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", wavfile.WavFileWarning)
        rate, data = wavfile.read(io.BytesIO(buf))
    assert (
        rate == 24414
        and data.dtype == np.float32
        and data.shape[1:] == (5,)
        and np.isfinite(data).all()
    )
    return data.T.copy()


def fetch():
    C.mkdir(parents=True, exist_ok=True)
    b = C / "bound.txt"
    used = sum(int(x) for x in b.read_text().splitlines()) if b.exists() else 0
    last = 0.0
    with requests.Session() as session:
        session.headers.update({"Accept-Encoding": "identity"})
        for i, (long, path, n, h) in enumerate(objects(), 1):
            t = C / h
            host, version = dataset(long)
            if t.exists():
                assert sha(t.read_bytes()) == h
                continue
            for j in range(4):
                if used + n + 1 > MAX_BYTES or shutil.disk_usage(C).free < 5200000000:
                    raise ValueError("resource")
                time.sleep(max(0, last + 0.5 - time.monotonic()))
                last = time.monotonic()
                used += n + 1
                with b.open("a") as f:
                    f.write(str(n + 1) + "\n")
                try:
                    with session.get(
                        host + "/resolve/" + version + "/" + path,
                        stream=True,
                        timeout=(8, 25),
                    ) as x:
                        if x.status_code == 429:
                            time.sleep(305)
                            continue
                        if x.status_code in (408, 500, 502, 503, 504):
                            time.sleep(5)
                            continue
                        if x.status_code != 200:
                            raise ValueError((x.status_code, i))
                        data = x.raw.read(n + 1)
                        if len(data) != n:
                            raise IOError("short")
                        if sha(data) != h:
                            raise ValueError((i, "sha256"))
                        temp = C / (h + ".part")
                        temp.write_bytes(data)
                        temp.replace(t)
                        break
                except (requests.RequestException, IOError):
                    time.sleep(4)
                except Exception as e:
                    if isinstance(e, ValueError):
                        raise
                    raise RuntimeError((i, type(e).__name__)) from None
            else:
                raise RuntimeError(("attempts", i))
            if i % 50 == 0:
                print("wav", i, "bound", used, flush=True)
    print("verified", sum(1 for _ in objects()), "bound", used)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["select", "fetch"])
    a = p.parse_args()
    (manifest if a.action == "select" else fetch)()
