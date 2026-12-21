"""Memory-bounded public video decoder. No caller or sound fields are requested here."""

import argparse, io, time, re, shutil, tempfile, hashlib
from pathlib import Path
import numpy as np
from selection import FOLDERS, file, HERE, PROJECT
from frames import BASE, REV, CACHE, read, save, sha, poses
import requests

BASE_FOLDER = PROJECT / "cache" / "silent"
PACK = 4
T = 8
D = 56
SZ = 2 * D
# Byte and wall limits cover all uncached public responses, including failed attempts.
CAP = 1_850_000_000


def keys(part):
    paths = read(file(part))
    assert len({r["stem"] for a, b in paths for r in (a, b)}) > 5
    assert len({r["name"] for p in paths for r in p}) == len(paths) * 2
    for a, b in paths:
        for q in (a, b):
            assert q["k"] in (1, 2, 5) and re.fullmatch(
                r"clips/juvExpBP0" + str(q["k"]) + r"/BP_[0-9_-]+/[0-9]+\.mp4",
                q["name"],
            )
            assert 1000 < q["size"] <= 1_200_000 and re.fullmatch(
                "[0-9a-f]{64}", q["sha"]
            )
        assert (
            a["k"] == b["k"]
            and a["stem"] == b["stem"]
            and a["day"] == b["day"]
            and 5 <= a["n"] == b["n"] <= 15
        )
    return paths


def watch():
    if (PROJECT / "PAUSE").exists() or shutil.disk_usage(PROJECT).free < 5_000_000_000:
        raise RuntimeError("resource stop")


class Client:
    def __init__(self, deadline, online):
        self.last = 0
        self.deadline = deadline
        self.online = online
        self.path = BASE_FOLDER / "charged.txt"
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
            time.sleep(max(0, self.last + 0.85 - time.monotonic()))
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
                            min(
                                350,
                                max(305, int(reply.headers.get("Retry-After", "305"))),
                            )
                        )
                        continue
                    if status in [408, 500, 502, 503, 504]:
                        time.sleep(8 + 4 * attempt)
                        continue
                    if status != 200:
                        raise ValueError(("http", status))
                    x = reply.raw.read(n)
            except requests.RequestException:
                time.sleep(8)
                continue
            except ValueError:
                raise
            except Exception as e:
                raise RuntimeError(type(e).__name__) from None
            if len(x) != n - 1 or sha(x) != d["sha"]:
                raise ValueError("object integrity")
            self.downloaded += len(x)
            return x
        raise RuntimeError("bounded retries exhausted")


def windows(points):
    center = np.median(
        0.85 * points[:, :, 1].astype(float) + 0.15 * points[:, :, 0], axis=0
    )
    return np.rint(center).astype(int)


def extract(b, xyz, n):
    import av

    views = xyz[:2]
    centers = [windows(x) for x in views]
    m = views[0].shape[1]
    result = np.empty((m, 2, T, D, D), np.uint8)
    take = np.rint(np.linspace(0, n - 1, T)).astype(int)
    with av.open(io.BytesIO(b), mode="r", format="mp4") as container:
        vid = container.streams.video[0]
        assert (
            vid.cctx.width == 2976
            and vid.cctx.height == 2016
            and vid.cctx.name == "mpeg4"
            and vid.frames == n
        )
        vid.cctx.thread_count = 1
        i = -1
        for i, fr in enumerate(container.decode(video=0)):
            assert (
                i < n
                and fr.width == 2976
                and fr.height == 2016
                and fr.format.name == "yuv420p"
            )
            ix = np.flatnonzero(take == i)
            if len(ix):
                plane = fr.planes[0]
                gray = np.frombuffer(
                    plane, np.uint8, count=2016 * plane.line_size
                ).reshape(2016, -1)[:, :2976]
                for v, (y0, y1) in enumerate([(724, 2016), (0, 724)]):
                    for j, (u, w) in enumerate(centers[v]):
                        x = max(994, min(int(u) + 994 - D, 2976 - SZ))
                        y = max(y0, min(int(w) + y0 - D, y1 - SZ))
                        patch = gray[y : y + SZ, x : x + SZ]
                        # Integer mean so the crop transform does not depend on a scaler library.
                        p = patch.reshape(D, 2, D, 2).sum((1, 3), dtype=np.uint16)
                        result[j, v, ix] = ((p + 2) // 4).astype("u1")
        assert i + 1 == n
    return (
        result,
        np.stack([a[take].transpose(1, 0, 2, 3) for a in views], axis=1),
        xyz[2][take].transpose(1, 0, 2, 3),
    )


def packet(files, all_points, client):
    data = [extract(client.download(d), all_points[d["name"]], d["n"]) for d in files]
    return dict(
        luma=np.stack([x[0] for x in data]),
        xy=np.stack([x[1] for x in data]),
        position=np.stack([x[2] for x in data]),
        row=np.array([d["row"] for d in files], dtype="<i4"),
    )


def digest(record):
    h = hashlib.sha256()
    for k in ("luma", "xy", "position", "row"):
        h.update(k.encode())
        h.update(np.ascontiguousarray(record[k]).tobytes())
    return h.hexdigest()


def control(record, files):
    n = len(files)
    m = 3 if files[0]["k"] == 2 else 4
    assert set(record) == {"luma", "xy", "position", "row"}
    assert (
        record["luma"].shape == (n, m, 2, T, D, D) and record["luma"].dtype == np.uint8
    )
    assert record["xy"].shape == (n, m, 2, T, 5, 2) and record["position"].shape == (
        n,
        m,
        T,
        5,
        3,
    )
    assert np.isfinite(record["xy"]).all() and np.isfinite(record["position"]).all()
    assert record["row"].tolist() == [r["row"] for r in files]


def blocks(part):
    rows = keys(part)
    for i in range(0, len(rows), PACK):
        files = [r for p in rows[i : i + PACK] for r in p]
        yield f"{part}-{i // PACK:03d}.npz", files


def run(part, client, folder=BASE_FOLDER):
    start = time.monotonic()
    listing = keys(part)
    files = [r for a, b in listing for r in (a, b)]
    folder.mkdir(exist_ok=True, parents=True)
    records = {}
    all_points = None
    count = (len(listing) + PACK - 1) // PACK
    for i, (name, group) in enumerate(blocks(part)):
        p = folder / name
        if not p.exists():
            watch()
            if all_points is None:
                all_points = poses([d["name"] for d in files])
            data = packet(group, all_points, client)
            control(data, group)
            with tempfile.NamedTemporaryFile(
                dir=folder, prefix="temp-", suffix=".npz", delete=False
            ) as f:
                np.savez_compressed(f, **data)
                temp = Path(f.name)
            with np.load(temp, allow_pickle=False) as saved:
                assert digest(saved) == digest(data)
            if p.exists():
                raise FileExistsError(name)
            temp.replace(p)
        with np.load(p, allow_pickle=False) as z:
            r = {k: z[k] for k in z.files}
        control(r, group)
        records[name] = dict(
            content=digest(r),
            size=p.stat().st_size,
            archive=sha(p.read_bytes()),
            count=len(group),
        )
        if i % 10 == 0 or i == count - 1:
            print(
                part,
                i + 1,
                client.cnt,
                client.downloaded,
                round(time.monotonic() - start, 1),
                flush=True,
            )
    src = {"version": REV, "manifest": sha(file(part).read_bytes()), "objects": records}
    note = folder / (part + ".json")
    if not note.exists():
        save(note, src)
    assert read(note) == src
    pin = HERE / (part + ".inputs.json")
    if pin.exists():
        assert read(pin)["manifest"] == src["manifest"] and {
            k: w["content"] for k, w in read(pin)["objects"].items()
        } == {k: w["content"] for k, w in records.items()}
    print(
        "TENSORS",
        part,
        len(files),
        sum(x["size"] for x in records.values()),
        sha(note.read_bytes()),
        flush=True,
    )


def fixture():
    dev = read(PROJECT / "vision" / "videos.json")[::12]
    points = poses([d["video_path"] for d in dev])
    c = Client(time.monotonic() + 120, False)
    for d in dev:
        q = d["video_path"]
        b = c.download(d)
        z = extract(b, points[q], d["n_frames"])
        print(d["date"], z[0].shape, sha(z[0].tobytes())[:12], flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("part", choices=FOLDERS + ["fixture"], nargs="+")
    a.add_argument("--fetch", action="store_true")
    a.add_argument("--seconds", type=int, default=5400)
    args = a.parse_args()
    BASE_FOLDER.mkdir(exist_ok=True, parents=True)
    c = Client(time.monotonic() + max(30, min(args.seconds, 7200)), args.fetch)
    for part in args.part:
        if part == "fixture":
            fixture()
        else:
            run(part, c)
