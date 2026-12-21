"""Select fresh recordings without colors, caller fields, or video access."""

from pathlib import Path
from collections import defaultdict, Counter
import sys, argparse

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT / "vision"))
from frames import rows, read, sha, save, Remote
from listing import listing
from choose import EXCLUDE

DATES = {
    1: ["2021-08-02", "2021-08-07", "2021-08-08"],
    2: ["2022-05-24", "2022-05-25", "2022-05-26"],
    5: ["2023-07-10", "2023-07-11", "2023-07-12"],
}
MAN = HERE / "files.json"


def h(t):
    return sha(("FlockTrace color|" + t).encode())


def select():
    skip = EXCLUDE | {x["video_stem"] for x in read(PROJECT / "vision/videos.json")}
    skip |= {
        Path(r["path"]).stem.rsplit("_", 1)[0]
        for r in read(PROJECT / "sample/files.json")
        if r["path"].endswith(".wav")
    }
    # Exclude first development clips, both vision groups and the illustrative GitHub sample.
    candidates = defaultdict(list)
    for r in rows():
        k = int(r["experiment"][-1])
        if r["date"] not in DATES[k] or r["video_stem"] in skip:
            continue
        if not 5 <= r["n_frames"] <= 13:
            continue
        candidates[k, r["date"]].append(r)
    result = []
    for k in DATES:
        available = listing(k)
        for t in DATES[k]:
            files = defaultdict(list)
            for r in candidates[k, t]:
                path = r["video_path"]
                if path in available and available[path]["size"] <= 1_000_000:
                    files[r["video_stem"]].append(r)
            target = 8 if k != 5 else 24
            print(k, t, len(files), target, flush=True)
            assert len(files) >= target
            for name in sorted(files, key=h)[:target]:
                pick = min(files[name], key=lambda r: h(r["video_path"]))
                result.append(
                    dict(
                        **pick,
                        **available[pick["video_path"]],
                        k=k,
                        group="confirm" if k == 5 and t != DATES[5][0] else "pilot",
                    )
                )
    assert len(result) == len({r["video_stem"] for r in result}) == 120
    assert len({r["sha"] for r in result}) == 120
    return result


def get():
    q = read(MAN)
    assert len(q) == 120
    cap = Remote(95_000_000)
    for i, r in enumerate(q):
        cap.fetch(r["video_path"], r)
        if i % 24 == 23:
            print(i + 1, cap.used, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage", choices=["select", "fetch"])
    mode = a.parse_args().stage
    if mode == "select":
        v = select()
        print(len(v), sum(x["size"] for x in v), Counter(x["group"] for x in v))
        if not MAN.exists():
            save(MAN, v)
        assert v == read(MAN)
    else:
        get()
