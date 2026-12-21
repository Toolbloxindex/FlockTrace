"""Pin the public release immediately preceding the BP05 correction."""

from pathlib import Path
import requests, json, hashlib, time, argparse, re

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DEST = PROJECT / "cache" / "previous"
NOW = PROJECT / "cache" / "ordinary"
PRIOR = "ece7b1ba74437972cce1578f32d0d1efd3518c46"
SOURCE = "https://huggingface.co/datasets/songbirdini/v33da"
RELEASE = "d8c4d256864474d1d58810c25ac9c9c4b01d8db2"
MAN = HERE / "previous.json"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(p, a):
    with p.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(a, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def request(address, limit):
    with requests.get(
        address, headers={"Accept-Encoding": "identity"}, timeout=(8, 64), stream=True
    ) as reply:
        if reply.status_code != 200:
            raise RuntimeError(("HTTP", reply.status_code))
        data = reply.raw.read(limit + 1)
        if len(data) > limit:
            raise RuntimeError("oversize")
        return data


def manifest():
    rows = json.loads(
        request(
            "https://huggingface.co/api/datasets/songbirdini/v33da/tree/" + PRIOR,
            2_000_000,
        )
    )
    files = {r["path"]: r for r in rows}
    seq = []
    current = read(PROJECT / "stream/main.json")
    assert current["revision"] == RELEASE and current["source"] == SOURCE
    for i, r in enumerate(current["files"]):
        name = r["name"]
        assert name == f"v33da-{i:05d}.parquet"
        f = files[name]
        h = f["lfs"]["oid"]
        n = f["size"]
        assert re.fullmatch("[a-f0-9]{64}", h) and 2_500_000 < n < 11_000_000
        seq.append(dict(name=name, size=n, sha256=h, changed=h != r["sha256"]))
    assert len(seq) == 23 and [i for i, x in enumerate(seq) if x["changed"]] == list(
        range(18, 23)
    )
    return dict(revision=PRIOR, source=SOURCE, files=seq)


def paths(old):
    what = read(MAN if old else PROJECT / "stream/main.json")
    assert what["source"] == SOURCE and what["revision"] == (PRIOR if old else RELEASE)
    for i, r in enumerate(what["files"]):
        name = r["name"]
        assert name == f"v33da-{i:05d}.parquet"
        path = (DEST if old and r["changed"] else NOW) / name
        assert sha(path.read_bytes()) == r["sha256"]
        yield path


def fetch():
    DEST.mkdir(parents=True, exist_ok=True)
    total = 0
    data = read(MAN)
    assert data["source"] == SOURCE and data["revision"] == PRIOR
    for i, r in enumerate(data["files"]):
        if not r["changed"]:
            continue
        name = r["name"]
        assert name == f"v33da-{i:05d}.parquet"
        path = DEST / name
        if not path.exists():
            time.sleep(0.8)
            total += r["size"]
            if total > 45_000_000:
                raise RuntimeError("cap")
            body = request(SOURCE + "/resolve/" + PRIOR + "/" + name, r["size"])
            assert sha(body) == r["sha256"] and len(body) == r["size"]
            with path.open("xb") as f:
                f.write(body)
            print(name, len(body), flush=True)
    assert len(list(paths(True))) == 23
    print("Previous metadata checked, bytes fetched", total)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage", choices=["pin", "fetch"])
    mode = a.parse_args().stage
    if mode == "pin":
        obj = manifest()
        if not MAN.exists():
            save(MAN, obj)
        assert obj == read(MAN)
        print(sha(MAN.read_bytes()))
    else:
        fetch()
