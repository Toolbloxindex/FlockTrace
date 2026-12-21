"""Reproduce the curated replay panel. No gallery frame contributes to model fitting."""

from cases import CACHE, HERE, CLIPS, META, sha, read, save, pool
import argparse, re, requests, time

# Explicit editorial selection after scoring for contrast and inspection only.
PICKS = [
    [8, "Four in range", 3],
    [80, "A long miss", 2],
    [30, "Right dots, wrong names", 2],
    [3, "Two close tags", 2],
    [47, "One tag drifts", 1],
    [90, "Four close estimates", 0],
    [25, "A difficult day", 0],
    [34, "One large error", 2],
    [136, "All four missed", 3],
]


def create():
    sample = list(pool())
    assert len(sample) == 138
    panels = []
    for j, title, tag in PICKS:
        row = sample[j][0]
        panels.append(dict(title=title, focus=tag, **row))
    if not CLIPS.exists():
        save(CLIPS, panels)
    assert panels == read(CLIPS)


def fetch():
    rem = read(META)
    assert (
        rem["source"] == "https://huggingface.co/datasets/songbirdini/v33da"
        and rem["revision"] == "d8c4d256864474d1d58810c25ac9c9c4b01d8db2"
    )
    total = 0
    for v in read(CLIPS):
        for kind, n, h, name in [
            ("video", v["size"], v["sha"], v["video_path"]),
            ("audio", v["audio_size"], v["audio_sha"], v["audio_path"]),
        ]:
            assert re.fullmatch("[a-f0-9]{64}", h) and 100 < n < 2000000
            assert re.fullmatch(
                r"(?:audio|clips)/juvExpBP0[125]/BP_[0-9_-]+(?:/[0-9]+\.mp4|\.wav)",
                name,
            )
            dest = (
                (CACHE / "footage" / (h + ".mp4"))
                if kind == "video"
                else (CACHE / "ordinary" / "waves" / h)
            )
            if not dest.exists():
                time.sleep(1.0)
                total += n + 1
                assert total < 15000000
                with requests.get(
                    rem["source"] + "/resolve/" + rem["revision"] + "/" + name,
                    stream=True,
                    timeout=(8, 45),
                ) as res:
                    assert res.status_code == 200
                    blob = res.raw.read(n + 1)
                    assert len(blob) == n and sha(blob) == h
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with dest.open("xb") as f:
                        f.write(blob)
            assert dest.stat().st_size == n and sha(dest.read_bytes()) == h
        print(v["date"], v["title"], v["n_frames"], flush=True)
    print("Gallery ready", total)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--inventory", action="store_true")
    a.add_argument("--fetch", action="store_true")
    o = a.parse_args()
    if o.inventory:
        create()
    if o.fetch:
        fetch()
