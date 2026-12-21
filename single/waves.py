"""Fetch only the 5,611 public, preselected microphone clips. No analysis or target access."""

from sample import m, DATA, get, INVENTORY, WAV, sha, PARTS
import hashlib, json, requests, re, shutil, time
from pathlib import Path
from datetime import datetime, timezone

EXPECTED = "d8d109f60cbf80289f4f3e48042a7b622e8a875de496b15574c3faec764eb843"
LEDGER = DATA / "single.jsonl"
MAX = 525_000_000


def objects():
    assert sha(INVENTORY) == EXPECTED
    index = json.loads(INVENTORY.read_bytes())
    for part in PARTS:
        for name, (size, digest) in index[part]["files"].items():
            assert re.fullmatch("audio/" + part + r"/BP_[0-9_-]+\.wav", name)
            assert size < 400000 and re.fullmatch(r"[0-9a-f]{64}", digest)
            yield name, size, digest


def verify():
    done = 0
    count = 0
    for name, size, digest in objects():
        p = WAV / digest
        if p.exists():
            assert p.stat().st_size == size and sha(p) == digest
            count += 1
            done += size
    print("verified clips", count, "bytes", done, flush=True)
    return count


def charged():
    return (
        sum(json.loads(x)["bound"] for x in LEDGER.read_text().splitlines())
        if LEDGER.exists()
        else 0
    )


def log(**fields):
    with LEDGER.open("a", encoding="ascii") as f:
        f.write(
            json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), **fields))
            + "\n"
        )


def main():
    for s in m["files"]:
        get(s)
    WAV.mkdir(parents=True, exist_ok=True)
    verify()
    used = charged()
    last = 0.0
    with requests.Session() as session:
        session.headers.update({"Accept-Encoding": "identity"})
        for i, (name, size, digest) in enumerate(objects(), 1):
            p = WAV / digest
            if p.exists():
                continue
            u = m["source"] + "/resolve/" + m["revision"] + "/" + name
            for j in range(5):
                if (
                    shutil.disk_usage(DATA).free < size + 5_000_000_000
                    or used + size + 1 > MAX
                ):
                    raise RuntimeError("Resource cap")
                time.sleep(max(0.0, last + 0.48 - time.monotonic()))
                last = time.monotonic()
                used += size + 1
                log(bound=size + 1, part=i, attempt=j)
                try:
                    with session.get(u, stream=True, timeout=(8, 28)) as r:
                        reset = re.search(r"t=(\d+)", r.headers.get("RateLimit", ""))
                        remain = re.search(r"r=(\d+)", r.headers.get("RateLimit", ""))
                        wait = int(reset.group(1)) + 2 if reset else 305
                        if r.status_code == 429:
                            time.sleep(min(wait, 605))
                            continue
                        if r.status_code in (408, 500, 502, 503, 504):
                            time.sleep(3 * (2**j))
                            continue
                        if r.status_code != 200:
                            raise ValueError((i, r.status_code))
                        data = r.raw.read(size + 1)
                        if len(data) != size:
                            raise IOError("short read")
                        if hashlib.sha256(data).hexdigest() != digest:
                            raise ValueError((i, "sha256"))
                        temp = WAV / (digest + ".part")
                        temp.write_bytes(data)
                        temp.replace(p)
                        if remain and int(remain.group(1)) < 100:
                            time.sleep(min(wait, 605))
                        break
                except (requests.RequestException, IOError):
                    time.sleep(3 * (2**j))
                except Exception as e:
                    # Do not log possible signed redirect URLs.
                    if isinstance(e, ValueError):
                        raise
                    raise RuntimeError((i, type(e).__name__)) from None
            else:
                raise RuntimeError(("exhausted", i))
            if i % 100 == 0 or i in [1, 1363, 5611]:
                print(i, "of 5611", used, "reserved bytes", flush=True)
    assert verify() == 5611
    print("Bound with retries", charged())


if __name__ == "__main__":
    main()
