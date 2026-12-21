"""Index the pinned public MP4 objects, with no identity labels or frame decoding."""

import time, re, json
from urllib.parse import unquote
from frames import CACHE, REV, rows, requests, read, save


def listing(k):
    assert k in (1, 2, 5)
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"video{k}.json"
    if p.exists():
        return read(p)
    prefix = f"clips/juvExpBP0{k}/"
    root = (
        "https://huggingface.co/api/datasets/songbirdini/v33da/tree/"
        + REV
        + "/"
        + prefix[:-1]
    )
    url = root + "?recursive=true&expand=false"
    files = {}
    for _ in range(24):
        assert unquote(url).startswith(root + "?")
        with requests.get(
            url, timeout=(8, 36), stream=True, headers={"Accept-Encoding": "identity"}
        ) as r:
            if r.status_code != 200:
                raise RuntimeError(("http", r.status_code))
            body = r.raw.read(800_000)
            if len(body) == 800_000:
                raise RuntimeError("oversize")
            for d in json.loads(body):
                name = d["path"]
                if d["type"] == "directory":
                    assert re.fullmatch(prefix + r"BP_[0-9_-]+", name)
                    continue
                assert re.fullmatch(prefix + r"BP_[0-9_-]+/[0-9]+\.mp4", name)
                h = d["lfs"]["oid"]
                size = d["size"]
                assert (
                    re.fullmatch("[0-9a-f]{64}", h)
                    and size == d["lfs"]["size"]
                    and 1000 < size < 65_000_000
                )
                assert name not in files
                files[name] = dict(size=size, sha=h)
            url = r.links.get("next", {}).get("url")
        if not url:
            break
        time.sleep(0.8)
    assert not url
    save(p, files)
    return files


if __name__ == "__main__":
    data = list(rows())
    for k in (1, 2, 5):
        d = listing(k)
        covered = [r for r in data if r["video_path"] in d]
        print(
            k,
            len(d),
            sum(v["size"] for v in d.values()),
            len(covered),
            len({r["video_stem"] for r in covered}),
            flush=True,
        )
        for t in sorted({r["date"] for r in covered}):
            f = [r for r in covered if r["date"] == t]
            ok = [r for r in f if 4 <= r["n_frames"] <= 17]
            print(
                t,
                len(f),
                len(ok),
                len({r["video_stem"] for r in ok}),
                sum(d[r["video_path"]]["size"] for r in ok),
                flush=True,
            )
