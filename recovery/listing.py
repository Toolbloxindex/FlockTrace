"""Pin public long-context aliases and available short WAVs without reading any labels."""

import json, re, requests, time
from pathlib import Path
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
CACHE = PROJECT / "cache"
PADS = CACHE / "pads"
ORD = CACHE / "ordinary"
S = PROJECT / "stream"
BIRDS = ["juvExpBP0" + b for b in "125"]


def read(p):
    return json.loads(p.read_bytes())


def dataset(pad):
    meta = read(S / ("files.json" if pad else "main.json"))
    assert meta["source"] == "https://huggingface.co/datasets/songbirdini/v33da" + (
        "_pp" if pad else ""
    )
    assert meta["revision"] == (
        "bfbd233f0e83a1dbb7159f0b830f2e3bda16c3d7"
        if pad
        else "d8c4d256864474d1d58810c25ac9c9c4b01d8db2"
    )
    return meta


def index(bird, pad):
    assert bird in BIRDS
    cache = (PADS if pad else ORD) / (bird + ".json")
    meta = dataset(pad)
    folder = ("padded/" if pad else "") + "audio/" + bird
    url = (
        meta["source"].replace(".co/datasets/", ".co/api/datasets/")
        + "/tree/"
        + meta["revision"]
        + "/"
        + folder
        + "?recursive=false&expand=false"
    )
    key = url.split("?")[0] + "?"
    if not cache.is_file():
        data = []
        for _ in range(24):
            with requests.get(url, timeout=(8, 30)) as r:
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
    data = read(cache)
    table = {}
    for v in data:
        p = v["path"]
        h = v["lfs"]["oid"]
        n = v["size"]
        assert p.startswith(folder + "/") and p not in table and n == v["lfs"]["size"]
        assert re.fullmatch("[a-f0-9]{64}", h)
        table[p] = [n, h]
    return table


if __name__ == "__main__":
    for b in BIRDS:
        for pad in [False, True] if b in BIRDS[1:] else [False]:
            d = index(b, pad)
            print(
                b, pad, len(d), sum(v[0] for v in d.values()), next(iter(d)), flush=True
            )
