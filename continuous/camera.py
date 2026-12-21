"""Build the public-video calibration tensors with a content check before decoding."""

from select_frames import P, PROJECT, HERE, SAMPLES, sha, read, save
from frames import BASE, REV, CACHE, poses
import argparse, requests, io, time, re, shutil, tempfile
import numpy as np
from pathlib import Path

INDEX_HASH = "599c3488f59bb5a84dbd164e6a448c917a0f79339934fb3ff5f3f13d6319671e"
STORE = PROJECT / "cache" / "eyes"
H, W = 324, 496
BLOCK = 6
CAP = 460_000_000


def screen(frame):
    assert (frame.width, frame.height) == (2976, 2016)
    small = frame.reformat(width=744, height=504, format="yuv444p")
    return np.stack(
        [
            np.frombuffer(p, dtype="u1").reshape(504, p.line_size)[180:, 248:744]
            for p in small.planes
        ]
    )


def pix_to_local(x):
    return x * 4.0 - np.array([0.5, 2.5])


def local_to_pix(x):
    return (x + np.array([0.5, 2.5])) * 0.25


def decode(blob, n):
    import av

    with av.open(io.BytesIO(blob), mode="r", format="mp4") as video:
        s = video.streams.video[0]
        assert (
            s.frames == n and s.cctx.width == 2976 and s.cctx.height == 2016 and n <= 16
        )
        s.cctx.thread_count = 1
        for j, im in enumerate(video.decode(video=0)):
            if j == n // 2:
                return screen(im)
    raise RuntimeError("missing center")


class Client:
    def __init__(self, deadline, online):
        self.last = 0
        self.deadline = deadline
        self.online = online
        self.path = STORE / "charged.txt"
        self.total = (
            sum(int(t) for t in self.path.read_text().split())
            if self.path.exists()
            else 0
        )
        self.cnt = 0
        self.downloaded = 0
        self.session = requests.Session()
        self.session.headers.update({"Accept-Encoding": "identity"})

    def download(self, d):
        p = CACHE / (d["sha"] + ".mp4")
        if p.is_file():
            x = p.read_bytes()
            assert sha(x) == d["sha"] and len(x) == d["size"]
            return x
        if not self.online:
            raise RuntimeError("missing object, pass --fetch for public files")
        n = d["size"] + 1
        for attempt in range(5):
            if time.monotonic() > self.deadline:
                raise RuntimeError("time limit")
            time.sleep(max(0, self.last + 0.90 - time.monotonic()))
            if self.total + n > CAP:
                raise RuntimeError("transfer limit")
            self.last = time.monotonic()
            self.total += n
            self.cnt += 1
            with self.path.open("a") as f:
                f.write(str(n) + "\n")
            try:
                with self.session.get(
                    BASE + "/resolve/" + REV + "/" + d["name"],
                    timeout=(8, 36),
                    stream=True,
                ) as reply:
                    status = reply.status_code
                    if status == 429:
                        time.sleep(
                            max(
                                305,
                                min(600, int(reply.headers.get("Retry-After", "305"))),
                            )
                        )
                        continue
                    if status in [408, 500, 502, 503, 504]:
                        time.sleep(8 + attempt * 3)
                        continue
                    if status != 200:
                        raise ValueError(("http", status))
                    raw = reply.raw.read(n)
                    if len(raw) == n - 1 and sha(raw) == d["sha"]:
                        self.downloaded += len(raw)
                        return raw
                    if len(raw) == n - 1:
                        raise ValueError("digest")
            except requests.RequestException:
                time.sleep(6)
            except ValueError:
                raise
            except Exception as exc:
                raise RuntimeError(type(exc).__name__) from None
        raise RuntimeError("download not complete")


def rows(part, n=None):
    assert sha(P.read_bytes()) == INDEX_HASH
    r = read(P)[part]
    assert len(r) == sum(SAMPLES[part].values())
    for item in r:
        assert (
            re.fullmatch(r"clips/juvExpBP01/BP_[0-9_-]+/[0-9]+\.mp4", item["name"])
            and item["day"] in SAMPLES[part]
        )
        assert 1000 < item["size"] <= 1_300_000 and re.fullmatch(
            "[a-f0-9]{64}", item["sha"]
        )
    return r[:n]


def packet(part, j):
    return STORE / f"{part}-{j // BLOCK:03d}.npz"


def digest(v):
    return sha(np.ascontiguousarray(v).tobytes())


def acquire(part, client):
    subset = rows(part)
    out = {}
    start = time.monotonic()
    for j in range(0, len(subset), BLOCK):
        if (PROJECT / "PAUSE").exists() or shutil.disk_usage(PROJECT).free < 5200000000:
            raise RuntimeError("resource stop")
        q = subset[j : j + BLOCK]
        p = packet(part, j)
        if not p.exists():
            x = np.stack([decode(client.download(t), t["n"]) for t in q])
            assert x.shape == (len(q), 3, H, W) and x.dtype == np.uint8
            with tempfile.NamedTemporaryFile(
                dir=STORE, suffix=".npz", delete=False
            ) as f:
                tmp = Path(f.name)
                np.savez_compressed(f, image=x, id=np.array([v["sha"] for v in q]))
            if p.exists():
                raise FileExistsError(p)
            tmp.replace(p)
        with np.load(p, allow_pickle=False) as t:
            assert t["id"].tolist() == [v["sha"] for v in q]
            out[p.name] = digest(t["image"])
        if j % 60 == 0 or j + BLOCK >= len(subset):
            print(
                part,
                j + len(q),
                client.cnt,
                client.downloaded,
                round(time.monotonic() - start, 1),
                flush=True,
            )
    label = STORE / (part + ".json")
    cert = HERE / (part + ".images.json")
    if not label.exists():
        save(label, out)
    assert read(label) == out
    if cert.exists():
        assert read(cert) == out
    print(part, sha(label.read_bytes()), flush=True)


def images(part, n=None):
    subset = rows(part, n)
    sign = HERE / (part + ".images.json")
    pin = read(sign) if sign.exists() else {}
    pix = []
    for j in range(0, len(subset), BLOCK):
        path = packet(part, j)
        with np.load(path, allow_pickle=False) as f:
            q = f["image"]
            if pin:
                assert digest(q) == pin[path.name]
            pix.append(q)
    return np.concatenate(pix)[: len(subset)]


def points(part, n=None):
    subset = rows(part, n)
    by = poses([r["name"] for r in subset])
    p = np.stack([by[r["name"]][0][r["n"] // 2] for r in subset])
    assert p.shape == (len(subset), 4, 5, 2) and np.isfinite(p).all()
    return p


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("part", nargs="+", choices=sorted(SAMPLES))
    a.add_argument("--fetch", action="store_true")
    o = a.parse_args()
    STORE.mkdir(exist_ok=True, parents=True)
    client = Client(time.monotonic() + 3600, o.fetch)
    for k in o.part:
        acquire(k, client)
