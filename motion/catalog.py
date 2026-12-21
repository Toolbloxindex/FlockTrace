"""Pin individual body sensor recordings from the original release, without audio decoding."""

import json, re, time, hashlib
from pathlib import Path
from urllib.parse import unquote
import requests

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
CACHE = PROJECT / "cache" / "motion"
META = json.loads((PROJECT / "stream/main.json").read_bytes())
BASE = "https://huggingface.co/datasets/songbirdini/v33da"
REV = "d8c4d256864474d1d58810c25ac9c9c4b01d8db2"
assert META["source"] == BASE and META["revision"] == REV


def sha(x):
    return hashlib.sha256(x).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(p, a):
    with p.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(a, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def listing(n):
    assert n in (1, 2, 5)
    CACHE.mkdir(exist_ok=True, parents=True)
    p = CACHE / f"group{n}.json"
    if p.is_file():
        return read(p)
    root = f"https://huggingface.co/api/datasets/songbirdini/v33da/tree/{REV}/accelerometer/juvExpBP0{n}"
    url = root + "?recursive=false&expand=false"
    files = {}
    for _ in range(24):
        assert unquote(url).startswith(root + "?")
        r = requests.get(url, timeout=(8, 36))
        r.raise_for_status()
        for d in r.json():
            name = d["path"]
            assert re.fullmatch(
                r"accelerometer/juvExpBP0" + str(n) + r"/BP_[0-9_-]+\.wav", name
            )
            code = d["lfs"]["oid"]
            size = d["size"]
            assert (
                re.fullmatch("[0-9a-f]{64}", code)
                and size == d["lfs"]["size"]
                and 1000 < size < 600000
            )
            assert name not in files
            files[name] = [size, code]
        url = r.links.get("next", {}).get("url")
        if not url:
            break
        time.sleep(0.65)
    assert not url
    save(p, files)
    return files


if __name__ == "__main__":
    import collections

    for i in [1, 2, 5]:
        f = listing(i)
        print(
            i,
            len(f),
            sum(x[0] for x in f.values()),
            collections.Counter(Path(k).stem.split("_")[1] for k in f),
            flush=True,
        )
