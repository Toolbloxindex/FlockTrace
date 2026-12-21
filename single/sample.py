"""Identify the single-caller files using public names, dates, sizes and checksums only."""

from pathlib import Path
import sys
import argparse, json, requests, time, re
from urllib.parse import unquote
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from stream.ordinary import MANIFEST as m, DATA, get
from split import groups
from source import save, fetch, sha

PARTS = ["juvExpBP02", "juvExpBP05"]
INVENTORY = HERE / "files.json"
WAV = DATA / "waves"


def query(bird):
    src = (
        m["source"].replace("huggingface.co/datasets", "huggingface.co/api/datasets")
        + "/tree/"
        + m["revision"]
        + "/audio/"
    )
    assert bird in PARTS
    url = src + bird + "?recursive=false&expand=false"
    index = []
    for page in range(16):
        x = requests.get(url, timeout=(8, 30))
        if x.status_code != 200:
            raise ValueError(x.status_code)
        index.extend(x.json())
        url = x.links.get("next", {}).get("url")
        if not url:
            break
        assert unquote(url).startswith(src + bird + "?")
        time.sleep(0.45)
    assert not url
    return index


def public_table(bird, online):
    f = DATA / (bird + ".json")
    index = query(bird) if online else json.loads(f.read_bytes())
    table = {}
    for v in index:
        name = v["path"]
        assert name not in table and v["size"] == v["lfs"]["size"]
        assert re.fullmatch("audio/" + bird + r"/BP_[0-9_-]+\.wav", name)
        assert re.fullmatch("[a-f0-9]{64}", v["lfs"]["oid"])
        table[name] = [v["size"], v["lfs"]["oid"]]
    return table


def metadata(extra=()):
    for shard in m["files"]:
        p = DATA / shard["name"]
        assert sha(p) == shard["sha256"]
        yield from pq.read_table(
            p,
            columns=["date", "experiment", "video_stem", "audio_path", *extra],
            use_threads=False,
        ).to_pylist()


def inventory(online=False):
    fetch(False)
    overlap = {
        s
        for part in ["train", "tune", "pilot", "bp02", "bp05"]
        for _, s in groups(part)
    }
    q = list(metadata())
    out = {}
    for bird in PARTS:
        table = public_table(bird, online)
        take = {}
        missing = []
        stems = set()
        for row in q:
            if row["experiment"] != bird or row["video_stem"] in overlap:
                continue
            k = row["audio_path"]
            if k not in table:
                missing.append(k)
                continue
            assert k not in take
            take[k] = table[k]
            stems.add(row["video_stem"])
        out[bird] = dict(files=take, unavailable=sorted(missing), recordings=len(stems))
        print(
            bird,
            len(take),
            len(missing),
            len(stems),
            sum(v[0] for v in take.values()),
            max(v[0] for v in take.values()),
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    for shard in m["files"]:
        get(shard)
    v = inventory(not a.record)
    if a.record:
        assert not INVENTORY.exists()
        save(INVENTORY, v)
    assert json.loads(INVENTORY.read_bytes()) == v
    print(sha(INVENTORY))
