"""Take one camera observation per recording. File and date choices precede pixel access."""

from frames import HERE, PROJECT, sha, read, save, Remote, rows
import argparse
from collections import defaultdict, Counter

DATES = {
    1: ["2021-08-04", "2021-08-08", "2021-08-09"],
    2: ["2022-05-24", "2022-05-25", "2022-05-26"],
    5: ["2023-07-10", "2023-07-11", "2023-07-12"],
}
EXCLUDE = {
    "BP_2021-08-08_06-07-02_377038_0020000",
    "BP_2022-05-25_06-07-02_024712_0020000",
    "BP_2023-07-11_06-00-03_520826_0000000",
}
MAN = HERE / "videos.json"


def h(name):
    return sha(("FlockTrace video|" + name).encode())


def select():
    raw = defaultdict(list)
    client = Remote(32_000_000)
    chosen = read(PROJECT / "motion/cases.json")
    with_body = {x["body"].replace("accelerometer/", "audio/") for x in chosen}
    dates = {d for v in DATES.values() for d in v}
    for r in rows():
        if r["date"] not in dates or r["video_stem"] in EXCLUDE:
            continue
        raw[r["date"], r["video_stem"]].append(r)
    result = []
    for k in DATES:
        for day in DATES[k]:
            options = [s for (d, s) in raw if d == day]

            def priority(s):
                return (
                    not any(x["audio_path"] in with_body for x in raw[day, s]),
                    h(s),
                )

            n = 0
            for s in sorted(options, key=priority):
                if n == 12:
                    break
                files = client.listing(k, s)
                avail = [
                    r
                    for r in raw[day, s]
                    if r["video_path"] in files and 4 <= r["n_frames"] <= 17
                ]
                if not avail:
                    continue
                pick = min(
                    avail,
                    key=lambda r: (
                        r["audio_path"] not in with_body,
                        h(r["video_path"]),
                    ),
                )
                name = pick["video_path"]
                rec = files[name]
                result.append(
                    dict(**pick, **rec, k=k, body=pick["audio_path"] in with_body)
                )
                n += 1
            print(day, n, len(options), client.used, flush=True)
            assert n == 12
    assert len({r["video_stem"] for r in result}) == 108
    return result


def fetch():
    selected = read(MAN)
    assert len(selected) == 108 and len({d["sha"] for d in selected}) == 108
    client = Remote(175_000_000)
    for i, d in enumerate(selected):
        client.fetch(d["video_path"], d)
        if i % 12 == 11:
            print("verified", i + 1, client.used, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("stage", choices=["select", "fetch"])
    opt = a.parse_args()
    if opt.stage == "select":
        v = select()
        print(
            len(v),
            sum(x["size"] for x in v),
            Counter(x["date"] for x in v if x["body"]),
            flush=True,
        )
        if not MAN.exists():
            save(MAN, v)
        assert v == read(MAN)
    else:
        fetch()
