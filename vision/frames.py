"""Fetch only whitelisted paths from the released V33DA camera recordings."""

from pathlib import Path
import numpy as np
import requests, json, hashlib, time, re, io
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
CACHE = PROJECT / "cache" / "footage"
SHORT = PROJECT / "cache" / "ordinary"
BASE = "https://huggingface.co/datasets/songbirdini/v33da"
REV = "d8c4d256864474d1d58810c25ac9c9c4b01d8db2"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(p, v):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(v, f, allow_nan=False, indent=2, sort_keys=True)
        f.write("\n")


def rows():
    meta = read(PROJECT / "stream/main.json")
    assert meta["source"] == BASE and meta["revision"] == REV
    for v in meta["files"]:
        p = SHORT / v["name"]
        assert sha(p.read_bytes()) == v["sha256"]
        yield from pq.read_table(
            p,
            columns=[
                "video_stem",
                "n_frames",
                "date",
                "experiment",
                "video_path",
                "audio_path",
            ],
            use_threads=False,
        ).to_pylist()


def poses(by_path):
    keys = list(by_path)
    output = {}
    for v in read(PROJECT / "stream/main.json")["files"]:
        p = SHORT / v["name"]
        assert sha(p.read_bytes()) == v["sha256"]
        for r in pq.read_table(
            p,
            columns=[
                "video_path",
                "n_frames",
                "keypoints_2d_top",
                "keypoints_2d_back",
                "keypoints_3d",
            ],
            filters=[("video_path", "in", keys)],
            use_threads=False,
        ).to_pylist():
            x = [
                np.load(io.BytesIO(r["keypoints_" + k]), allow_pickle=False)
                for k in ("2d_top", "2d_back", "3d")
            ]
            assert len(x[0]) == len(x[1]) == len(x[2]) == r["n_frames"]
            assert all(np.isfinite(a).all() for a in x)
            output[r["video_path"]] = x
    assert len(keys) == len(output)
    return output


class Remote:
    def __init__(self, cap):
        self.last = 0
        self.cap = cap
        self.used = 0
        self.session = requests.Session()
        self.session.headers.update({"Accept-Encoding": "identity"})

    def get(self, url, n):
        for i in range(3):
            time.sleep(max(0, self.last + 0.68 - time.monotonic()))
            self.last = time.monotonic()
            if self.used + n > self.cap:
                raise RuntimeError("transfer limit")
            try:
                with self.session.get(url, timeout=(8, 36), stream=True) as reply:
                    if reply.status_code == 429:
                        raise ValueError("rate limit")
                    if reply.status_code in (408, 500, 502, 503, 504):
                        time.sleep(5)
                        continue
                    if reply.status_code != 200:
                        raise ValueError(("http", reply.status_code))
                    self.used += n
                    b = reply.raw.read(n)
                    if len(b) >= n:
                        raise ValueError("response length")
                    self.used -= n - len(b)
                    return b
            except requests.RequestException:
                time.sleep(3)
            except ValueError:
                raise
            except Exception as e:
                raise RuntimeError(type(e).__name__) from None
        raise RuntimeError("network")

    def listing(self, k, stem):
        assert k in (1, 2, 5) and re.fullmatch(r"BP_[0-9_-]+", stem)
        q = CACHE / "index" / f"{stem}.json"
        if q.is_file():
            return read(q)
        root = f"clips/juvExpBP0{k}/" + stem
        url = (
            "https://huggingface.co/api/datasets/songbirdini/v33da/tree/"
            + REV
            + "/"
            + root
        )
        data = json.loads(self.get(url, 1_000_000))
        assert len(data) < 1000
        items = {}
        for d in data:
            p = d["path"]
            assert re.fullmatch(root + r"/[0-9]+\.mp4", p)
            items[p] = dict(size=d["size"], sha=d["lfs"]["oid"])
        save(q, items)
        return items

    def fetch(self, name, d):
        assert re.fullmatch(r"clips/juvExpBP0[125]/BP_[0-9_-]+/[0-9]+\.mp4", name)
        n = d["size"]
        h = d["sha"]
        assert 1000 < n < 12_000_000 and re.fullmatch("[a-f0-9]{64}", h)
        p = CACHE / (h + ".mp4")
        if not p.exists():
            b = self.get(BASE + "/resolve/" + REV + "/" + name, n + 1)
            assert sha(b) == h and len(b) == n
            p.parent.mkdir(exist_ok=True, parents=True)
            with p.open("xb") as f:
                f.write(b)
        assert p.stat().st_size == n and sha(p.read_bytes()) == h
        return p


def decode(d):
    import av

    path = CACHE / (d["sha"] + ".mp4")
    assert sha(path.read_bytes()) == d["sha"]
    with av.open(str(path), mode="r", format="mp4") as f:
        v = f.streams.video[0]
        assert v.cctx.width <= 4200 and v.cctx.height <= 2400 and 1 <= v.frames <= 64
        v.cctx.thread_count = 1
        for frame in f.decode(video=0):
            yield frame.to_ndarray(format="rgb24")


def example():
    test = [("2021-08-08", 1), ("2022-05-25", 2), ("2023-07-11", 5)]
    official = {r["video_path"]: r for r in rows()}
    r = Remote(28_000_000)
    selected = {}
    for day, k in test:
        stem = sorted({v["video_stem"] for v in official.values() if v["date"] == day})[
            0
        ]
        listing = r.listing(k, stem)
        names = [p for p in listing if p in official]
        key = sorted(names, key=lambda p: (abs(official[p]["n_frames"] - 6), p))[0]
        r.fetch(key, listing[key])
        selected[key] = listing[key]
        print(day, stem, key, official[key]["n_frames"], flush=True)
    if not (CACHE / "sample.json").exists():
        save(CACHE / "sample.json", selected)
    assert read(CACHE / "sample.json") == selected
    print("bytes", r.used)


if __name__ == "__main__":
    example()
